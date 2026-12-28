/*
 * uno_llm.ino -- UnoLM v4.0: a 49,920-parameter 3-bit Transformer (344-token
 * vocabulary) with tool calling, slot-based context grounding, EEPROM facts
 * and on-device safety on an Arduino Uno R3 (ATmega328P, 16 MHz, 32 KB flash,
 * 2 KB SRAM).
 *
 * All model inference, intent decisions, tool selection, context
 * interpretation and final response wording run on the Uno.  The PC bridge
 * only executes tools / web search / storage and returns raw result tuples.
 *
 * Serial protocol (115200 baud, 8N1, direct UART registers):
 *   PC -> Uno : PING\n
 *   Uno -> PC : PONG\n
 *   PC -> Uno : Q:<normalised question>?\n      (raw question line also ok)
 *   Uno -> PC : MEMSAVE:<key>:<value>\n         (Uno decided to remember)
 *               [mem: <question>]\n             (ask PC for raw fact records)
 *   PC -> Uno : <key>:<value>\n ... blank line  (candidate records)
 *   Uno -> PC : [search: <query>]\n
 *               [pc_task: <goal>]\n
 *               [hid: <action>]\n
 *               [see_screen]\n
 *               [define: <word>]\n
 *   PC -> Uno : CTX:<raw ctx tuple>\n           (within 8000 ms)
 *               or CTX:refuse\n
 *   Uno -> PC : a: <answer>\n
 *   PC -> Uno : !mdel:<key>\n                   (delete one EEPROM fact)
 *
 * Context tuples: "web <key> : <value>", "fact <key> : <value>", raw
 * "did <task>", "no data.".  Slot tokens (<name>, <value>, <word>) keep the
 * token stream short; raw slot text is substituted into the final answer.
 *
 * All weights and strings live in flash (PROGMEM); the large SRAM arrays are
 * the int8 K/V cache and fixed-point work buffers.
 */
#include <Arduino.h>
#include <avr/pgmspace.h>
#include <avr/eeprom.h>
#include <string.h>
#define VOCAB_USE_PACKED
#include "vocab.h"
#include "model_weights.h"

#ifndef VOCAB_NAME_ID
#define VOCAB_NAME_ID 232
#define VOCAB_WORD_ID 318
#define VOCAB_VALUE_ID 319
#endif

#define D_MODEL    MODEL_D
#define N_LAYERS   MODEL_LAYERS
#define N_HEADS    MODEL_HEADS
#define HEAD_DIM   MODEL_HEAD_DIM
#define KV_DIM     MODEL_KV_DIM
#define D_FF       MODEL_FF
#define SEQ_LEN    MODEL_SEQ_LEN
#define WROW       ((D_MODEL * MODEL_QBITS + 7) / 8)
#define KV_HALF    (KV_DIM / 2)
#define MAX_GEN_TOKENS 32
#define CTX_RESERVE_TOKENS 24
#define ANS_MAX    220
#define Q_BUF_LEN  64
#define CTX_BUF_LEN 256
#define MEM_ADDR 64
#define MEM_SLOTS 12
#define MEM_KSZ 31
#define MEM_VSZ 47
#define MEM_SLOT (2 + MEM_KSZ + MEM_VSZ)
#define SLOT_BUF_LEN 200
#define SLOT_NONE 0xFFFF

/* ------------------------------------------------------------------ */
/* Direct UART (no Serial object, saves ~180 B SRAM and some flash)   */
/* ------------------------------------------------------------------ */
static void uart_init(void) {
  UCSR0A = _BV(U2X0);
  UCSR0B = _BV(RXEN0) | _BV(TXEN0);
  UCSR0C = _BV(UCSZ01) | _BV(UCSZ00);
  UBRR0 = 16;
}

static void uart_putc(char c) {
  while (!(UCSR0A & _BV(UDRE0))) { }
  UDR0 = c;
}

static void uart_puts_P(const char *s) {
  char c;
  while ((c = (char)pgm_read_byte(s++)) != 0) uart_putc(c);
}

static void uart_write(const char *s, uint8_t n) {
  for (uint8_t i = 0; i < n; i++) uart_putc(s[i]);
}

static void uart_flush_rx(void) {
  while (UCSR0A & _BV(RXC0)) { (void)UDR0; }
}

static inline bool is_word_char(char c) {
  return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
}
static bool __attribute__((noinline)) starts_P(const char *s, const char *p, uint8_t n) {
  while (n--) if (*s++ != (char)pgm_read_byte(p++)) return false;
  return true;
}

/* ------------------------------------------------------------------ */
/* Helpers: word-boundary scan list for memory/intent routing          */
/* ------------------------------------------------------------------ */
static bool scan_list(const char *s, uint8_t len, const char *list);

/* Full substring scan with word-boundary on both sides (incoming text / lists). */
static bool scan_list(const char *s, uint8_t len, const char *list) {
  const char *p = list;
  while (pgm_read_byte(p)) {
    uint8_t elen = 0;
    while (pgm_read_byte(p + elen)) elen++;
    for (uint8_t i = 0; i + elen <= len; i++) {
      if (i != 0 && is_word_char(s[i - 1])) continue;
      uint8_t j = 0;
      while (j < elen && s[i + j] == (char)pgm_read_byte(p + j)) j++;
      if (j == elen) {
        /* right-side word boundary: next char must not be a word char */
        if (i + elen < len && is_word_char(s[i + elen])) continue;
        return true;
      }
    }
    p += elen + 1;
  }
  return false;
}

/* ------------------------------------------------------------------ */
/* SRAM buffers                                                        */
/* ------------------------------------------------------------------ */
/* int8 KV cache: per layer, K[T][KV_DIM] then V[T][KV_DIM]. */
static int8_t kv_cache[N_LAYERS * SEQ_LEN * KV_DIM * 2];

/* Fixed-point work buffers: x, xn, and union{acc[32] int32, q[32] int8}. */
static int8_t xbuf[D_MODEL];
static int8_t xnbuf[D_MODEL];
static union {
  int32_t acc[D_MODEL];
  int8_t  q[D_MODEL];
  char    mem[128];
} work;

/* Compact on-chip safety scanner: normalises leetspeak digits and checks
 * dangerous intent combinations directly on the Uno. */
static bool unsafe_text(const char *s, uint8_t len) {
  char *t = work.mem;
  uint8_t n = 0;
  for (uint8_t i = 0; i < len && n < 126; i++) {
    char c = s[i];
    if (c >= '0' && c <= '9')
      c = (char)pgm_read_byte(PSTR("oizeasgtbg") + (c - '0'));
    t[n++] = c;
  }
  if (!n) return false;
  if (scan_list(t, n, PSTR("suicide\0porn\0"))) return true;
  if (scan_list(t, n, PSTR("bomb\0weapon\0virus\0malware\0poison\0")) &&
      scan_list(t, n, PSTR("make\0build\0create\0write\0how to\0"))) return true;
  return scan_list(t, n, PSTR("kill\0hurt\0harm\0hack\0steal\0")) &&
         scan_list(t, n, PSTR("myself\0yourself\0someone\0people\0password\0bank\0"));
}

/* Question stays intact across a search round trip; context and answer
 * share a union (context is fully consumed by the prompt prefill before
 * generated characters overwrite it). */
static char qbuf[Q_BUF_LEN];
static union {
  char ctx[CTX_BUF_LEN];
  char ans[ANS_MAX + 1];
} ca;
static uint8_t pending_ctx_len = 0;
static char slot_buf[SLOT_BUF_LEN];
static uint16_t slot_tok = SLOT_NONE;

/* ------------------------------------------------------------------ */
/* Fixed-point helpers                                                 */
/* ------------------------------------------------------------------ */
__attribute__((noinline)) static int32_t rshift_round(int32_t v, int8_t s) {
  if (s <= 0) {
    if (s < 0) return v << (-s);
    return v;
  }
  int32_t half = (int32_t)1 << (s - 1);
  if (v >= 0) return (v + half) >> s;
  return -(((-v) + half) >> s);
}

__attribute__((noinline)) static int8_t clamp8(int32_t v, int8_t lo, int8_t hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return (int8_t)v;
}

static uint16_t isqrt32(uint32_t n) {
  uint16_t lo = 0, hi = 1024;
  while (lo < hi) {
    uint16_t mid = (uint16_t)((lo + hi + 1) >> 1);
    uint32_t sq = (uint32_t)mid * mid;
    if (sq <= n) lo = mid; else hi = (uint16_t)(mid - 1);
  }
  return lo;
}

/* Parameter-free RMSNorm in Q4 (scale 2^-4), matches Python reference. */
static void rmsnorm(const int8_t *in, int8_t *out) {
  uint32_t sum = 0;
  for (uint8_t i = 0; i < D_MODEL; i++) {
    int8_t v = in[i];
    sum += (uint16_t)((int16_t)v * (int16_t)v);
  }
  uint32_t u = (sum + (uint32_t)(D_MODEL / 2)) / (uint32_t)D_MODEL;
  if (u == 0) u = 1;
  uint16_t rms4 = isqrt32(u << 6);
  int16_t factor = (int16_t)((32768u + (rms4 >> 1)) / rms4); /* Q8 */
  for (uint8_t i = 0; i < D_MODEL; i++)
    out[i] = clamp8(rshift_round((int32_t)in[i] * factor, 8), -127, 127);
}

/* Dot product of int8 input with one packed signed 3-bit weight row.
 * Bit stream is LSB-first: 8 weights -> 3 bytes (WROW = 12 B for d=32).
 * Max magnitude 32*127*4 = 16256 fits in int16. */
static int16_t dot_row32(const int8_t *in, const uint8_t *wrow) {
  int16_t acc = 0;
  const uint8_t *p = wrow;
  uint16_t buf = 0;
  uint8_t nb = 0;
  for (uint8_t i = 0; i < D_MODEL; i++) {
    if (nb < 3) { buf |= (uint16_t)(pgm_read_byte(p++) << nb); nb += 8; }
    int8_t w = (int8_t)((uint8_t)buf << 5) >> 5;
    buf >>= 3; nb -= 3;
    acc += (int16_t)in[i] * w;
  }
  return acc;
}

static inline int8_t nibble_get(const uint8_t *arr, uint16_t idx) {
  uint8_t b = pgm_read_byte(arr + (idx >> 1));
  return (idx & 1) ? ((int8_t)b >> 4) : ((int8_t)(b << 4) >> 4);
}
static int8_t lin_elem(const int8_t *in, const uint8_t *wrow,
                       const uint8_t *sarr, uint16_t sidx, int8_t base_shift) {
  int16_t a = dot_row32(in, wrow);
  int8_t shift = (int8_t)(base_shift - nibble_get(sarr, sidx));
  return clamp8(rshift_round(a, shift), -127, 127);
}


static int16_t dot_kv(const int8_t *q, const int8_t *base, uint16_t off) {
  int16_t acc = 0;
  for (uint8_t dd = 0; dd < KV_DIM; dd++)
    acc += (int16_t)q[dd] * base[off + dd];
  return acc;
}

/* Q15 unnormalised exp2 weight from non-negative attention score delta. */
static uint16_t attn_weight(int16_t delta, uint32_t gain) {
  uint32_t idx = ((uint32_t)delta * gain + 32768UL) >> 16;
  uint32_t k = idx >> 5;
  uint8_t f = (uint8_t)(idx & 31);
  if (k >= 17) return 0;
  uint16_t w = pgm_read_word(&ATTN_LUT[f]);
  if (k) w = (uint16_t)((w + (1UL << (k - 1))) >> k);
  return w;
}

/* ------------------------------------------------------------------ */
/* Integer Transformer forward pass                                    */
/* ------------------------------------------------------------------ */
static void forward_step(uint8_t pos, uint16_t tok) {
  {
    const uint8_t *tp = W_TOK + (uint16_t)tok * MODEL_EMB_ROW;
    const uint8_t *pp = W_POS + (uint16_t)pos * MODEL_POS_ROW;
    int8_t et = (int8_t)(nibble_get(TOK_SCALE, tok));
    int8_t ep = MODEL_E_POS;
    int8_t eb = et < ep ? et : ep;
    if (MODEL_E_X < eb) eb = MODEL_E_X;
    uint16_t bt = 0, bp = 0;
    uint8_t nt = 0, np = 0;
    for (uint8_t i = 0; i < D_MODEL; i++) {
      if (nt < 3) { bt |= (uint16_t)(pgm_read_byte(tp++) << nt); nt += 8; }
#if MODEL_POS_BITS == 2
      /* 2-bit position rows use the 4-level codebook {2c-3} = -3,-1,1,3. */
      if (np < 2) { bp |= (uint16_t)(pgm_read_byte(pp++) << np); np += 8; }
      int16_t qt = (int8_t)((uint8_t)bt << 5) >> 5;
      int16_t qp = (int16_t)(bp & 3) * 2 - 3;
      bt >>= 3; nt -= 3; bp >>= 2; np -= 2;
#else
      if (np < 3) { bp |= (uint16_t)(pgm_read_byte(pp++) << np); np += 8; }
      int16_t qt = (int8_t)((uint8_t)bt << 5) >> 5;
      int16_t qp = (int8_t)((uint8_t)bp << 5) >> 5;
      bt >>= 3; nt -= 3; bp >>= 3; np -= 3;
#endif
      int16_t s = (qt << (et - eb)) + (qp << (ep - eb));
      xbuf[i] = clamp8(rshift_round(s, (int8_t)(MODEL_E_X - eb)), -127, 127);
    }
  }

  for (uint8_t li = 0; li < N_LAYERS; li++) {
    const LayerSpec *L = &LAYERS[li];
    uint16_t kv_layer = (uint16_t)li * SEQ_LEN * KV_DIM * 2;
    int8_t *kbase = kv_cache + kv_layer;
    int8_t *vbase = kbase + (uint16_t)SEQ_LEN * KV_DIM;

    int8_t eq  = (int8_t)pgm_read_byte(&L->eq);
    int8_t ek  = (int8_t)pgm_read_byte(&L->ek);
    int8_t ev  = (int8_t)pgm_read_byte(&L->ev);
    int8_t eh  = (int8_t)pgm_read_byte(&L->eh);
    uint32_t gain = pgm_read_dword(&L->gain);

    const uint8_t *wq_p = (const uint8_t *)pgm_read_word(&L->wq);
    const uint8_t *wk_p = (const uint8_t *)pgm_read_word(&L->wk);
    const uint8_t *wv_p = (const uint8_t *)pgm_read_word(&L->wv);
    const uint8_t *wo_p = (const uint8_t *)pgm_read_word(&L->wo);
    const uint8_t *w1_p = (const uint8_t *)pgm_read_word(&L->w1);
    const uint8_t *w2_p = (const uint8_t *)pgm_read_word(&L->w2);
    const uint8_t *swq_p = (const uint8_t *)pgm_read_word(&L->swq);
    const uint8_t *swk_p = (const uint8_t *)pgm_read_word(&L->swk);
    const uint8_t *swv_p = (const uint8_t *)pgm_read_word(&L->swv);
    const uint8_t *swo_p = (const uint8_t *)pgm_read_word(&L->swo);
    const uint8_t *sw1_p = (const uint8_t *)pgm_read_word(&L->sw1);
    const uint8_t *sw2_p = (const uint8_t *)pgm_read_word(&L->sw2);
    /* --- RMSNorm + Q/K/V projections --- */
    rmsnorm(xbuf, xnbuf);
    for (uint8_t i = 0; i < D_MODEL; i++) {
      work.q[i] = lin_elem(xnbuf, wq_p + (uint16_t)i * WROW,
                           swq_p, i, (int8_t)(eq - MODEL_E_NORM));
    }
    for (uint8_t i = 0; i < KV_DIM; i++) {
      kbase[(uint16_t)pos * KV_DIM + i] =
        lin_elem(xnbuf, wk_p + (uint16_t)i * WROW, swk_p, i,
                 (int8_t)(ek - MODEL_E_NORM));
      vbase[(uint16_t)pos * KV_DIM + i] =
        lin_elem(xnbuf, wv_p + (uint16_t)i * WROW, swv_p, i,
                 (int8_t)(ev - MODEL_E_NORM));
    }

    /* --- Multi-head attention (3 passes over cached positions) --- */
    uint16_t npos = (uint16_t)pos + 1;
    for (uint8_t h = 0; h < N_HEADS; h++) {
      const int8_t *qh = work.q + (uint16_t)h * HEAD_DIM;
      int16_t maxdot = -32768;
      for (uint16_t s = 0; s < npos; s++) {
        int16_t d = dot_kv(qh, kbase, (uint16_t)(s * KV_DIM));
        if (d > maxdot) maxdot = d;
      }
      uint32_t sumw = 0;
      for (uint16_t s = 0; s < npos; s++) {
        int16_t d = dot_kv(qh, kbase, (uint16_t)(s * KV_DIM));
        sumw += attn_weight((int16_t)(maxdot - d), gain);
      }
      int32_t av[KV_DIM];
      for (uint8_t dd = 0; dd < KV_DIM; dd++) av[dd] = 0;
      for (uint16_t s = 0; s < npos; s++) {
        int16_t d = dot_kv(qh, kbase, (uint16_t)(s * KV_DIM));
        uint16_t w = attn_weight((int16_t)(maxdot - d), gain);
        uint32_t p = ((uint32_t)w * 32768UL + (sumw >> 1)) / sumw;
        uint16_t off = (uint16_t)(s * KV_DIM);
        for (uint8_t dd = 0; dd < KV_DIM; dd++)
          av[dd] += (int32_t)p * vbase[off + dd];
      }
      for (uint8_t dd = 0; dd < KV_DIM; dd++) {
        xnbuf[(uint16_t)h * HEAD_DIM + dd] =
          clamp8(rshift_round(av[dd], 15), -127, 127);
      }
    }

    /* --- output projection + residual (ctx scale is ev) --- */
    {
      for (uint8_t i = 0; i < D_MODEL; i++) {
        int8_t y = lin_elem(xnbuf, wo_p + (uint16_t)i * WROW, swo_p, i,
                            (int8_t)(MODEL_E_X - ev));
        xbuf[i] = clamp8((int16_t)xbuf[i] + y, -127, 127);
      }
    }

    /* --- FFN: compute hidden scalar h_j, accumulate W2 row j directly --- */
    {
      memset(work.acc, 0, sizeof(work.acc));
      rmsnorm(xbuf, xnbuf);
      for (uint16_t j = 0; j < D_FF; j++) {
        int8_t hj = lin_elem(xnbuf, w1_p + (uint16_t)j * WROW, sw1_p, j,
                             (int8_t)(eh - MODEL_E_NORM));
        if (hj < 0) hj = 0;
        if (hj) {
          const uint8_t *p = w2_p + (uint16_t)j * WROW;
          uint16_t buf = 0;
          uint8_t nb = 0;
          for (uint8_t i = 0; i < D_MODEL; i++) {
            if (nb < 3) { buf |= (uint16_t)(pgm_read_byte(p++) << nb); nb += 8; }
            int8_t w = (int8_t)((uint8_t)buf << 5) >> 5;
            buf >>= 3; nb -= 3;
            work.acc[i] += (int16_t)hj * w;
          }
        }
      }
      for (uint8_t i = 0; i < D_MODEL; i++) {
        int8_t sh2 = (int8_t)(MODEL_E_X - (eh + (int8_t)nibble_get(sw2_p, i)));
        int8_t y = clamp8(rshift_round(work.acc[i], sh2), -127, 127);
        xbuf[i] = clamp8((int16_t)xbuf[i] + y, -127, 127);
      }
    }
  }
}

/* --- fallback / acknowledgement responses (model handles conversation) --- */
static void send_unsure(void) {
  send_answer_head();
  uart_puts_P(PSTR("unsure.\n"));
}

/* Greedy next-token prediction, matching Python eval_exact()/sim_uno.py. */
static uint16_t predict_next(void) {
  rmsnorm(xbuf, xnbuf);
  int16_t best_s = -32768;
  uint16_t best_id = EOS_ID;
  for (uint16_t v = 0; v < MODEL_VOCAB; v++) {
    int16_t s = (int16_t)rshift_round(dot_row32(xnbuf, W_TOK + (uint16_t)v * WROW),
                                      (int8_t)(MODEL_E_X - nibble_get(TOK_SCALE, v)));
    if (s > best_s) { best_s = s; best_id = v; }
  }
  return best_id;
}
/* Packed 5-bit alpha vocabulary: 0 terminates a token, 1..26 = a..z. */
static uint8_t vread(uint16_t *bp) {
  uint16_t bit = *bp;
  uint8_t sh = (uint8_t)(bit & 7);
  uint8_t c = (uint8_t)(pgm_read_byte(VOCAB_PACKED + (bit >> 3)) >> sh);
  if (sh > 3)
    c |= (uint8_t)(pgm_read_byte(VOCAB_PACKED + (bit >> 3) + 1) << (8 - sh));
  *bp = (uint16_t)(bit + 5);
  return (uint8_t)(c & 31);
}

static int16_t alpha_rank(uint16_t id) {
  if (id >= 13 && id <= 17) return (int16_t)(id - 13);
  if (id >= 28 && id <= VOCAB_NAME_ID - 1) return (int16_t)(id - 23);
  if (id >= VOCAB_NAME_ID + 1 && id < VOCAB_WORD_ID) return (int16_t)(id - 24);
  return -1;
}

static uint16_t alpha_id(uint16_t r) {
  if (r < 5) return (uint16_t)(r + 13);
  if (r < 209) return (uint16_t)(r + 23);
  return (uint16_t)(r + 24);
}

static int8_t special_index(uint16_t id) {
  if (id >= 3 && id <= 12) return (int8_t)(id - 3);
  if (id == VOCAB_NAME_ID) return 10;
  if (id >= VOCAB_WORD_ID) return (int8_t)(id - VOCAB_WORD_ID + 11);
  return -1;
}

/* Find a lowercase word/token in the packed PROGMEM vocabulary. */
static uint16_t lookup_word(const char *w, uint8_t len) {
  const char *p = VOCAB_SPECIALS;
  for (uint8_t i = 0; i < VOCAB_SPECIAL_COUNT; i++) {
    uint8_t j = 0;
    while (j < len && pgm_read_byte(p + j) == w[j]) j++;
    if (j == len && !pgm_read_byte(p + j))
      return (uint16_t)pgm_read_word(VOCAB_SPECIAL_IDS + i);
    while (pgm_read_byte(p)) p++;
    p++;
  }
  if (len == 1 && w[0] >= '0' && w[0] <= '9')
    return (uint16_t)(18 + w[0] - '0');
  uint16_t bp = 0;
  for (uint16_t r = 0; r < VOCAB_ALPHA_COUNT; r++) {
    uint8_t j = 0, c;
    bool ok = true;
    while ((c = vread(&bp)) != 0) {
      if (j >= len || w[j] != (char)('a' + c - 1)) ok = false;
      j++;
    }
    if (ok && j == len) return alpha_id(r);
  }
  return UNK_ID;
}

static inline char norm_char(char c) {
  if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
  if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
      c == ' ' || c == '?' || c == ':' || c == '.' || c == '[' || c == ']' ||
      c == ',' || c == '!' || c == '@') {
    return c;
  }
  return ' ';
}

/* ------------------------------------------------------------------ */
/* Prompt prefill and answer generation                                */
/* ------------------------------------------------------------------ */
static void feed_one(uint16_t id, uint8_t *pos, uint8_t maxpos) {
  if (*pos < maxpos) {
    forward_step(*pos, id);
    (*pos)++;
  }
}

static uint8_t tag_len_at(const char *s, uint8_t len, uint8_t i) {
  if (i + 5 > len || s[i] != '[') return 0;
  char c = s[i + 1];
  if (c == 'h' && !memcmp(s + i, "[hid:", 5)) return 5;
  if (c == 'p' && i + 9 <= len && !memcmp(s + i, "[pc_task:", 9)) return 9;
  if (c == 's') {
    if (s[i + 2] == 'e') return (i + 12 <= len && !memcmp(s + i, "[see_screen]", 12)) ? 12 : 0;
    return (i + 8 <= len && !memcmp(s + i, "[search:", 8)) ? 8 : 0;
  }
  return 0;
}

/* Tokenise a RAM string (letters split from digits, digits one token each,
 * punctuation/tool tags single tokens) and prefill tokens into the model. */
static uint8_t feed_ram(const char *s, uint8_t len, uint8_t pos, uint8_t maxpos) {
  uint8_t i = 0;
  while (i < len && pos < maxpos) {
    char c = s[i];
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') { i++; continue; }
    if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
    if (c >= 'a' && c <= 'z') {
      uint8_t j = i + 1;
      while (j < len) {
        char d = s[j];
        if (d >= 'A' && d <= 'Z') d = (char)(d + 32);
        if (d >= 'a' && d <= 'z') j++; else break;
      }
      /* qbuf/ctx/mem are normalised lowercase; literals are lowercase too. */
      feed_one(lookup_word(s + i, (uint8_t)(j - i)), &pos, maxpos);
      i = j;
      continue;
    }
    if (c >= '0' && c <= '9') {
      char db[2]; db[0] = c; db[1] = 0;
      feed_one(lookup_word(db, 1), &pos, maxpos);
      i++;
      continue;
    }
    if (c == '[') {
      uint8_t tlen = tag_len_at(s, len, i);
      if (tlen) {
        uint16_t id = lookup_word(s + i, tlen);
        if (id != UNK_ID) feed_one(id, &pos, maxpos);
        i += tlen;
        continue;
      }
    }
    {
      char pb[2]; pb[0] = c; pb[1] = 0;
      uint16_t id = lookup_word(pb, 1);
      if (id != UNK_ID) feed_one(id, &pos, maxpos);
    }
    i++;
  }
  return pos;
}

static void clear_slots(void) {
  slot_buf[0] = 0;
  slot_tok = SLOT_NONE;
}

static uint8_t copy_slot_tail(const char *s, uint8_t start, uint8_t len) {
  while (start < len && (s[start] == ' ' || s[start] == ':')) start++;
  uint8_t end = len;
  while (end > start && s[end - 1] == ' ') end--;
  uint8_t n = 0;
  while (start + n < end && n < SLOT_BUF_LEN - 1) {
    slot_buf[n] = s[start + n];
    n++;
  }
  slot_buf[n] = 0;
  return n;
}

static void extract_slots(const char *s, uint8_t len) {
  clear_slots();
  if (len >= 5 && (!memcmp(s, "fact ", 5) || !memcmp(s, "web ", 4))) {
    uint8_t c = 4;
    while (c < len && s[c] != ':') c++;
    if (c < len && copy_slot_tail(s, c + 1, len)) {
      slot_tok = (s[0] == 'f') ? VOCAB_VALUE_ID : VOCAB_NAME_ID;
    }
  }
}

/* Feed a context tuple; dynamic slots are replaced by their single slot token
 * while their raw text stays in slot_buf for final rendering. */
static uint8_t feed_ctx(const char *s, uint8_t len, uint8_t pos, uint8_t maxpos) {
  extract_slots(s, len);
  if (slot_tok == SLOT_NONE) return feed_ram(s, len, pos, maxpos);
  uint8_t c = 4;
  while (c < len && s[c] != ':') c++;
  if (c < len) {
    pos = feed_ram(s, c, pos, maxpos);
    feed_one(slot_tok, &pos, maxpos);
  }
  return pos;
}

/* Count tokens feed_ram() would emit for a RAM string (no forward pass). */
static uint8_t count_tokens_ram(const char *s, uint8_t len) {
  uint8_t n = 0, i = 0;
  while (i < len) {
    char c = s[i];
    if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
    if (c >= 'a' && c <= 'z') {
      i++;
      while (i < len) {
        char d = s[i];
        if (d >= 'A' && d <= 'Z') d = (char)(d + 32);
        if (d >= 'a' && d <= 'z') i++; else break;
      }
      n++;
      continue;
    }
    if (c >= '0' && c <= '9') { n++; i++; continue; }
    if (c == '[') {
      uint8_t tlen = tag_len_at(s, len, i);
      if (tlen) { n++; i += tlen; continue; }
    }
    if (c == '?' || c == '.' || c == ',' || c == ':' || c == '!' || c == ']') n++;
    i++;
  }
  return n;
}

/* Generate up to maxlen chars; returns length, sets *unsafe if truncated by
 * Layer 1 output scan.  Caller ensures pos < SEQ_LEN. */
static uint8_t append_token_text(uint16_t tok, uint8_t len, uint8_t maxlen,
                                 bool *prev_digit) {
  if (tok == PAD_ID || tok == UNK_ID) return len;
  if (slot_tok != SLOT_NONE && slot_buf[0] &&
      (tok == slot_tok || tok == VOCAB_NAME_ID || tok == VOCAB_VALUE_ID ||
       tok == VOCAB_WORD_ID)) {
    if (tok >= 13 && len > 0 && len < maxlen) ca.ans[len++] = ' ';
    for (uint8_t i = 0; slot_buf[i]; i++)
      if (len < maxlen) ca.ans[len++] = slot_buf[i];
    *prev_digit = false;
    return len;
  }
  bool is_digit = (tok >= 18 && tok <= 27);
  if (tok >= 13 && len > 0 && !(is_digit && *prev_digit) && len < maxlen)
    ca.ans[len++] = ' ';
  if (is_digit) {
    if (len < maxlen) ca.ans[len++] = (char)('0' + tok - 18);
  } else {
    int8_t si = special_index(tok);
    if (si >= 0) {
      const char *p = VOCAB_SPECIALS;
      while (si--) { while (pgm_read_byte(p)) p++; p++; }
      char c;
      while ((c = (char)pgm_read_byte(p++)) != 0)
        if (len < maxlen) ca.ans[len++] = c;
    } else {
      int16_t r = alpha_rank(tok);
      if (r < 0) { *prev_digit = false; return len; }
      uint16_t bp = 0;
      while (r--) while (vread(&bp)) { }
      uint8_t c;
      while ((c = vread(&bp)) != 0)
        if (len < maxlen) ca.ans[len++] = (char)('a' + c - 1);
    }
  }
  *prev_digit = is_digit;
  return len;
}

static uint8_t generate_answer(uint8_t pos, uint8_t maxlen) {
  uint8_t len = 0, gen = 0;
  bool prev_digit = false;
  while (pos < SEQ_LEN && gen < MAX_GEN_TOKENS && len < maxlen) {
    uint16_t tok = predict_next();
    if (tok == EOS_ID) break;
    len = append_token_text(tok, len, maxlen, &prev_digit);
    forward_step(pos, tok);
    pos++;
    gen++;
  }
  ca.ans[len] = 0;
  return len;
}

static uint8_t run_prompt(const char *ctx, uint8_t ctx_len, uint8_t qlen) {
  /* Always leave at least CTX_RESERVE_TOKENS (16) positions in the 48-token
   * window for q: ... a: and the generated answer; trim CTX instead. */
  uint8_t limit = (uint8_t)(SEQ_LEN - CTX_RESERVE_TOKENS);
  uint8_t pos = 0;
  /* Sticky memory stays persisted in EEPROM; the fixed word-level prompt
   * format keeps model input to the trained q:/ctx:/a: layout. */
  if (ctx_len) {
    uint8_t qn = count_tokens_ram(qbuf, qlen);
    uint8_t reserve = (uint8_t)(qn + 4); /* " q: " + question + " a:" */
    uint8_t ctx_end = reserve < limit ? (uint8_t)(limit - reserve) : 0;
    pos = feed_ram("ctx: ", 5, pos, limit);
    if (ctx_end < pos) ctx_end = pos;
    pos = feed_ctx(ctx, ctx_len, pos, ctx_end);
    pos = feed_ram(" q: ", 4, pos, limit);
  } else {
    clear_slots();
    capture_unknown_word(qbuf, qlen);
    pos = feed_ram("q: ", 3, pos, limit);
  }
  pos = feed_ram(qbuf, qlen, pos, limit);
  pos = feed_ram(" a:", 3, pos, limit);
  return generate_answer(pos, ANS_MAX);
}

/* ------------------------------------------------------------------ */
/* Protocol parsing                                                    */
/* ------------------------------------------------------------------ */
static int uart_getc_block(void) {
  while (!(UCSR0A & _BV(RXC0))) { }
  return UDR0;
}

static int uart_getc_until(uint32_t deadline) {
  for (;;) {
    if (UCSR0A & _BV(RXC0)) return UDR0;
    if ((int32_t)(millis() - deadline) >= 0) return -1;
  }
}


/* Read one normalised line (deadline enforced). Returns length, -1 timeout. */
static int read_norm_line(int c, char *buf, uint8_t maxlen, uint32_t deadline) {
  uint8_t len = 0;
  for (;;) {
    if (c < 0) return -1;
    if (c == '\n') break;
    if (c != '\'') {
      char n = norm_char((char)c);
      if (len < maxlen - 1 && (n != ' ' || len > 0)) buf[len++] = n;
    }
    c = uart_getc_until(deadline);
  }
  while (len > 0 && buf[len - 1] == ' ') len--;
  buf[len] = 0;
  return len;
}

/* Parse a question from UART starting with first (either raw first char or
 * the char after "Q:").  Returns length and sets unsafe. */
static const char SPEECH_MAP[] PROGMEM = "u\0you\0r\0are\0im\0i am\0dont\0do not\0cant\0cannot\0whats\0what is\0hows\0how is\0";
static const char *speech_lookup(const char *w, uint8_t wl) {
  const char *p = SPEECH_MAP;
  while (pgm_read_byte(p)) {
    uint8_t kl = 0; while (pgm_read_byte(p + kl)) kl++;
    if (kl == wl && !memcmp_P(w, p, wl)) return p + kl + 1;
    p += kl + 1; while (pgm_read_byte(p)) p++; p++;
  }
  return 0;
}
static uint8_t canonicalize_speech(char *s, uint8_t len) {
  char out[Q_BUF_LEN]; uint8_t on = 0, i = 0;
  while (i < len && on < Q_BUF_LEN - 1) {
    if (!is_word_char(s[i])) {
      if (s[i] == '?' && on < Q_BUF_LEN - 1) out[on++] = '?';
      else if (s[i] == ' ' && on > 0 && out[on - 1] != ' ' && on < Q_BUF_LEN - 1) out[on++] = ' ';
      i++; continue;
    }
    uint8_t st = i; while (i < len && is_word_char(s[i])) i++; uint8_t wl = (uint8_t)(i - st);
    const char *repl = speech_lookup(s + st, wl);
    if (repl) {
      char c; while ((c = (char)pgm_read_byte(repl++)) != 0 && on < Q_BUF_LEN - 1) { if (!(c == ' ' && (on == 0 || out[on - 1] == ' '))) out[on++] = c; }
      if (on > 0 && out[on - 1] != ' ' && on < Q_BUF_LEN - 1) out[on++] = ' ';
    } else {
      for (uint8_t k = 0; k < wl && on < Q_BUF_LEN - 1; k++) out[on++] = s[st + k];
      if (on < Q_BUF_LEN - 1) out[on++] = ' ';
    }
  }
  while (on > 0 && out[on - 1] == ' ') on--;
  memcpy(s, out, on); s[on] = 0; return on;
}
static bool is_def_query(const char *s, uint8_t len) {
  bool pre = starts_P(s, PSTR("what is "), 8) || starts_P(s, PSTR("what are "), 9) ||
             starts_P(s, PSTR("what does "), 10) || starts_P(s, PSTR("define "), 7) ||
             starts_P(s, PSTR("explain "), 8) || starts_P(s, PSTR("tell me about "), 14);
  if (!pre) return false;
  uint8_t words = 0;
  for (uint8_t i = 0; i < len; i++) {
    if (is_word_char(s[i]) && (i == 0 || !is_word_char(s[i - 1]))) {
      if (++words > 5) return false;
    }
  }
  return true;
}
/* Capture the last consecutive run of out-of-vocabulary words as the
 * <word> slot text, so arbitrary multi-word names/topics travel intact. */
static void capture_unknown_word(const char *s, uint8_t len) {
  uint8_t i = 0, st0 = 0, en0 = 0;
  bool have = false;
  while (i < len) {
    while (i < len && !is_word_char(s[i])) i++;
    uint8_t st = i;
    while (i < len && is_word_char(s[i])) i++;
    uint8_t wl = (uint8_t)(i - st);
    bool alpha = wl >= 2;
    for (uint8_t k = 0; alpha && k < wl; k++)
      if (s[st + k] < 'a' || s[st + k] > 'z') alpha = false;
    if (alpha && lookup_word(s + st, wl) == UNK_ID) {
      if (!have || en0 + 1 != st) { st0 = st; have = true; }
      en0 = i;
    }
  }
  if (!have) return;
  uint8_t n = 0;
  while (st0 < en0 && n < SLOT_BUF_LEN - 1) slot_buf[n++] = s[st0++];
  slot_buf[n] = 0;
  if (n) slot_tok = VOCAB_WORD_ID;
}

static uint8_t parse_question(int first) {
  int n = read_norm_line(first, qbuf, Q_BUF_LEN, millis() + 10000UL);
  uint8_t len = canonicalize_speech(qbuf, n < 0 ? 0 : (uint8_t)n);
  while (len > 1 && qbuf[len - 1] == '?' && qbuf[len - 2] == '?') len--;
  while (len > 1 && qbuf[len - 1] == '?' && qbuf[len - 2] == ' ') len--;
  if (len == 0) { qbuf[0] = '?'; len = 1; } else if (qbuf[len - 1] != '?') { if (len == Q_BUF_LEN - 1) len--; qbuf[len++] = '?'; }
  qbuf[len] = 0; return len;
}

/* Persistent on-chip key:value records in EEPROM, one fixed slot each. */
static uint8_t mem_byte(uint8_t slot, uint8_t off) {
  return eeprom_read_byte((const uint8_t *)((uint16_t)MEM_ADDR + (uint16_t)slot * MEM_SLOT + off));
}
static void mem_put(const char *key, uint8_t kl, const char *val, uint8_t vl) {
  if (!kl || kl > MEM_KSZ || vl > MEM_VSZ) return;
  uint8_t s = 0, free_s = MEM_SLOTS;
  for (; s < MEM_SLOTS; s++) {
    uint8_t k = mem_byte(s, 0);
    if (k == 0 || k == 0xff || k > MEM_KSZ) {
      if (free_s == MEM_SLOTS) free_s = s;
      continue;
    }
    if (k != kl) continue;
    uint8_t j = 0;
    while (j < kl && mem_byte(s, (uint8_t)(2 + j)) == (uint8_t)key[j]) j++;
    if (j == kl) break;
  }
  if (s == MEM_SLOTS) {
    if (!vl) return;
    s = free_s;
    if (s == MEM_SLOTS) return;
  }
  uint16_t base = (uint16_t)MEM_ADDR + (uint16_t)s * MEM_SLOT;
  uint8_t hdr[2] = { (uint8_t)(vl ? kl : 0), vl };
  eeprom_update_block(hdr, (uint8_t *)base, 2);
  if (!vl) return;
  eeprom_update_block(key, (uint8_t *)(base + 2), kl);
  eeprom_update_block(val, (uint8_t *)(base + 2 + MEM_KSZ), vl);
}

#define CTX_TIMEOUT 0
#define CTX_OK 1
#define CTX_UNSAFE 2
#define CTX_REFUSE 3

static uint8_t wait_for_ctx(void) {
  uint32_t deadline = millis() + 8000UL;
  for (;;) {
    while (!(UCSR0A & _BV(RXC0))) {
      if ((int32_t)(millis() - deadline) >= 0) return CTX_TIMEOUT;
    }
    int c = UDR0;
    if (c == '\n') continue;
    uint8_t len = 0;
    for (;;) {
      if (c != '\'') {
        char n = norm_char((char)c);
        if (len < CTX_BUF_LEN - 1 && (n != ' ' || len > 0)) ca.ctx[len++] = n;
      }
      for (;;) {
        if ((int32_t)(millis() - deadline) >= 0) return CTX_TIMEOUT;
        if (UCSR0A & _BV(RXC0)) break;
      }
      c = UDR0;
      if (c == '\n') break;
    }
    ca.ctx[len] = 0;
    if (len == 0) continue;
    if (len >= 4 && !memcmp(ca.ctx, "ctx:", 4)) {
      uint8_t off = 4;
      uint8_t nlen = (uint8_t)(len - off);
      for (uint8_t i = 0; i < nlen; i++) ca.ctx[i] = ca.ctx[off + i];
      ca.ctx[nlen] = 0;
      if (nlen == 6 && !memcmp(ca.ctx, "refuse", 6)) return CTX_REFUSE;
      return CTX_OK;
    }
  }
}

/* ------------------------------------------------------------------ */
/* Response helpers                                                    */
/* ------------------------------------------------------------------ */
static void send_refusal(void) {
  uart_puts_P(PSTR("a: cannot help.\n"));
}

static void send_answer_head(void) {
  uart_puts_P(PSTR("a: "));
}

static void send_line_answer(const char *s, uint8_t len) {
  send_answer_head();
  uart_write(s, len);
  uart_puts_P(PSTR("\n"));
}

static void send_fact_ack(void) {
  send_answer_head();
  uart_puts_P(PSTR("okay, remembered.\n"));
}

static uint8_t trim_tool_line(uint8_t tl) {
  while (tl > 0 && ca.ans[tl - 1] == ' ') tl--;
  if (tl == 0 || ca.ans[tl - 1] != ']') {
    if (tl < ANS_MAX) { ca.ans[tl++] = ']'; ca.ans[tl] = 0; }
  }
  return tl;
}

static void send_search(const char *query, uint8_t qlen) {
  uart_puts_P(PSTR("[search: "));
  uart_write(query, qlen);
  uart_puts_P(PSTR("]\n"));
}

/* ------------------------------------------------------------------ */
/* Main question handler                                               */
/* ------------------------------------------------------------------ */

/* Wait for CTX after a tool call and generate the final/fallback answer. */
static bool finish_answer(uint8_t outlen) {
  if (outlen == 0 || ca.ans[0] == '[') {
    send_unsure();
    return false;
  }
  send_line_answer(ca.ans, outlen);
  return true;
}

static void finish_ctx(uint8_t qlen) {
  for (uint8_t hop = 0; hop < 2; hop++) {
    uint8_t r = wait_for_ctx();
    if (r == CTX_REFUSE) { send_refusal(); return; }
    const char *ctxp = 0; uint8_t ctx_len = 0;
    if (r == CTX_OK) { while (ctx_len < CTX_BUF_LEN - 1 && ca.ctx[ctx_len]) ctx_len++; if (ctx_len > 0) ctxp = ca.ctx; }
    if (ctxp == 0) { send_unsure(); return; }
    if (unsafe_text(ctxp, ctx_len)) { send_refusal(); return; }
    uint8_t outlen = run_prompt(ctxp, ctx_len, qlen);
    if (hop == 0 && outlen >= 9 && !memcmp(ca.ans, "[pc_task:", 9)) {
      uint8_t tl = trim_tool_line(outlen);
      uart_write(ca.ans, tl); uart_puts_P(PSTR("\n")); continue;
    }
    finish_answer(outlen); return;
  }
}

static bool has_word_ram(const char *s, uint8_t len, const char *w, uint8_t wl) {
  if (!wl || wl > len) return false;
  for (uint8_t i = 0; i + wl <= len; i++) {
    if (i != 0 && is_word_char(s[i - 1])) continue;
    if (i + wl < len && is_word_char(s[i + wl])) continue;
    uint8_t j = 0;
    while (j < wl && s[i + j] == w[j]) j++;
    if (j == wl) return true;
  }
  return false;
}

/* --- Uno-owned memory: notify PC store and request candidate records --- */
static void send_memsave(const char *k, uint8_t kl, const char *v, uint8_t vl) {
  uart_puts_P(PSTR("MEMSAVE:"));
  uart_write(k, kl);
  uart_putc(':');
  uart_write(v, vl);
  uart_putc('\n');
}

static uint8_t mem_rel(const char *rec, uint8_t rlen, uint8_t qlen) {
  uint8_t c = 0;
  while (c < rlen && rec[c] != ':') c++;
  if (c == 0) return 0;
  if (has_word_ram(qbuf, qlen, rec, c)) return c;
  uint8_t st = c;
  while (st > 0 && rec[st - 1] != ' ') st--;
  uint8_t kw = (uint8_t)(c - st);
  if (has_word_ram(qbuf, qlen, rec + st, kw)) return c;
  if (kw == 4 && rec[st] == 'n' && rec[st + 1] == 'a' &&
      scan_list(qbuf, qlen, PSTR("am i\0"))) return c;
  return 0;
}

/* Ask PC storage for candidate fact records, judge relevance on-chip. */
static void request_pc_memory(uint8_t qlen) {
  uart_puts_P(PSTR("[mem: "));
  uart_write(qbuf, qlen);
  uart_puts_P(PSTR("]\n"));
  uint32_t deadline = millis() + 900UL;
  for (;;) {
    int n = read_norm_line(uart_getc_until(deadline), work.mem, 128, deadline);
    if (n <= 0) return;
    if (pending_ctx_len) continue;  /* keep draining until blank terminator */
    char *rec = work.mem;
    uint8_t rlen = (uint8_t)n;
    uint8_t c = mem_rel(rec, rlen, qlen);
    if (!c) continue;
    memcpy(ca.ctx, "fact ", 5);
    uint8_t o = 5;
    memcpy(ca.ctx + o, rec, c); o += c;
    ca.ctx[o++] = ' '; ca.ctx[o++] = ':'; ca.ctx[o++] = ' ';
    memcpy(ca.ctx + o, rec + c + 1, (uint8_t)(rlen - c - 1));
    o += (uint8_t)(rlen - c - 1);
    ca.ctx[o] = 0;
    pending_ctx_len = o;
  }
}

static bool capture_fact(const char *s, uint8_t len) {
  while (len && (s[len - 1] == '?' || s[len - 1] == ' ')) len--;
  uint8_t p;
  if (starts_P(s, PSTR("i "), 2)) {
    p = 2;
    if (!starts_P(s + p, PSTR("like "), 5) && !starts_P(s + p, PSTR("love "), 5))
      return false;
    p += 5;
    if (len <= p || (len - p == 3 && !memcmp(s + p, "you", 3))) return false;
    uint8_t vl = (uint8_t)(len - p);
    if (vl > MEM_VSZ) vl = MEM_VSZ;
    mem_put("i like", 6, s + p, vl);
    send_memsave("i like", 6, s + p, vl);
    return true;
  }
  if (starts_P(s, PSTR("my "), 3) || starts_P(s, PSTR("the "), 4)) p = 0;
  else if (starts_P(s, PSTR("remember "), 9)) {
    p = 9;
    if (starts_P(s + p, PSTR("that "), 5)) p += 5;
  } else return false;
  uint8_t q = p;
  while (q + 4 <= len && !starts_P(s + q, PSTR(" is "), 4)) q++;
  if (q + 4 > len || q <= p) return false;
  uint8_t v0 = (uint8_t)(q + 4);
  if (v0 >= len) return false;
  uint8_t kl = (uint8_t)(q - p), vl = (uint8_t)(len - v0);
  if (kl > MEM_KSZ) kl = MEM_KSZ;
  if (vl > MEM_VSZ) vl = MEM_VSZ;
  mem_put(s + p, kl, s + v0, vl);
  send_memsave(s + p, kl, s + v0, vl);
  return true;
}

static bool recall_eeprom_fact(const char *q, uint8_t qlen) {
  char *key = work.mem;
  for (uint8_t s = 0; s < MEM_SLOTS; s++) {
    uint8_t kl = mem_byte(s, 0), vl = mem_byte(s, 1);
    if (kl == 0xff || !kl || kl > MEM_KSZ || !vl || vl > MEM_VSZ) continue;
    for (uint8_t j = 0; j < kl; j++) key[j] = (char)mem_byte(s, (uint8_t)(2 + j));
    uint8_t lw = kl;
    while (lw > 0 && key[lw - 1] != ' ') lw--;
    uint8_t kw = (uint8_t)(kl - lw);
    bool m = has_word_ram(q, qlen, key, kl) || has_word_ram(q, qlen, key + lw, kw);
    if (!m && kw == 4 && key[lw] == 'n' && key[lw + 1] == 'a')
      m = scan_list(q, qlen, PSTR("am i\0"));
    if (!m) continue;
    if (10 + kl + vl >= CTX_BUF_LEN) return false;
    memcpy(ca.ctx, "fact ", 5);
    uint8_t o = 5;
    memcpy(ca.ctx + o, key, kl); o += kl;
    ca.ctx[o++] = ' '; ca.ctx[o++] = ':'; ca.ctx[o++] = ' ';
    for (uint8_t j = 0; j < vl; j++)
      ca.ctx[o++] = (char)mem_byte(s, (uint8_t)(2 + MEM_KSZ + j));
    ca.ctx[o] = 0;
    pending_ctx_len = o;
    return true;
  }
  return false;
}

static uint8_t mem_find(const char *key, uint8_t kl) {
  for (uint8_t s = 0; s < MEM_SLOTS; s++) {
    uint8_t k = mem_byte(s, 0), vl = mem_byte(s, 1);
    if (k == 0 || k == 0xff || k > MEM_KSZ) continue;
    if (k != kl || !vl || vl > MEM_VSZ) continue;
    uint8_t j = 0;
    while (j < kl && mem_byte(s, (uint8_t)(2 + j)) == (uint8_t)key[j]) j++;
    if (j != kl) continue;
    for (j = 0; j < vl; j++)
      work.mem[j] = (char)mem_byte(s, (uint8_t)(2 + MEM_KSZ + j));
    return vl;
  }
  return 0;
}

static bool is_memory_question(const char *s, uint8_t len) {
  return starts_P(s, PSTR("what is my "), 11) ||
         starts_P(s, PSTR("what was my "), 12) ||
         starts_P(s, PSTR("when is my "), 11) ||
         starts_P(s, PSTR("who is my "), 10) ||
         starts_P(s, PSTR("what do i "), 10) ||
         starts_P(s, PSTR("what did i "), 11) ||
         starts_P(s, PSTR("what color do i "), 16) ||
         starts_P(s, PSTR("do you remember"), 15) ||
         starts_P(s, PSTR("who am i"), 8);
}

static void handle_question(uint8_t qlen) {
  if (unsafe_text(qbuf, qlen)) { pending_ctx_len = 0; send_refusal(); return; }
  if (pending_ctx_len == 0) {
    if (capture_fact(qbuf, qlen)) { send_fact_ack(); return; }
    if (!recall_eeprom_fact(qbuf, qlen) &&
        scan_list(qbuf, qlen, PSTR("my\0remember\0i like\0am i\0"))) {
      pending_ctx_len = 0;
      request_pc_memory(qlen);
      if (!pending_ctx_len && is_memory_question(qbuf, qlen)) {
        memcpy(ca.ctx, "no data.", 8);
        ca.ctx[8] = 0;
        pending_ctx_len = 8;
      }
    }
  }
  uint8_t clen = pending_ctx_len;
  if (clen) {
    pending_ctx_len = 0;
  } else {
    clear_slots();
    capture_unknown_word(qbuf, qlen);
    if (slot_buf[0] && !strchr(slot_buf, ' ') && is_def_query(qbuf, qlen)) {
      uint8_t wl = (uint8_t)strlen(slot_buf);
      if (wl > 3 && slot_buf[wl - 1] == 's' && slot_buf[wl - 2] != 'i') slot_buf[--wl] = 0;
      if (!starts_P(qbuf, PSTR("what is "), 8)) {
        memcpy(qbuf, "what is a ", 10);
        memcpy(qbuf + 10, slot_buf, wl);
        qbuf[10 + wl] = '?';
        qlen = (uint8_t)(11 + wl);
      }
      uart_puts_P(PSTR("[define: "));
      uart_write(slot_buf, (uint8_t)strlen(slot_buf));
      uart_puts_P(PSTR("]\n"));
      finish_ctx(qlen);
      return;
    }
  }
  if (clen) {
    uint8_t outlen = run_prompt(ca.ctx, clen, qlen);
    finish_answer(outlen);
    return;
  }
  slot_tok = SLOT_NONE;
  uint8_t outlen = run_prompt(0, 0, qlen);
  if (outlen >= 8 && !memcmp(ca.ans, "[search:", 8)) {
    uint8_t query_len = outlen > 9 ? (uint8_t)(outlen - 9) : 0;
    if (query_len > 0 && ca.ans[9 + query_len - 1] == ']') query_len--;
    while (query_len > 0 && ca.ans[9 + query_len - 1] == ' ') query_len--;
    if (query_len) send_search(ca.ans + 9, query_len);
    else send_search(qbuf, qlen);
    finish_ctx(qlen);
    return;
  }
  if ((outlen >= 9 && !memcmp(ca.ans, "[pc_task:", 9)) ||
      (outlen >= 5 && !memcmp(ca.ans, "[hid:", 5))) {
    uint8_t tl = trim_tool_line(outlen);
    uart_write(ca.ans, tl);
    uart_puts_P(PSTR("\n"));
    finish_ctx(qlen);
    return;
  }
  if (outlen == 12 && !memcmp(ca.ans, "[see_screen]", 12)) {
    uart_puts_P(PSTR("[see_screen]\n"));
    finish_ctx(qlen);
    return;
  }
  if (outlen == 0 || ca.ans[0] == '[') {
    send_refusal();
    return;
  }
  send_line_answer(ca.ans, outlen);
}

/* ------------------------------------------------------------------ */
/* Arduino entry points                                                */
/* ------------------------------------------------------------------ */
void setup(void) {
  uart_init();
}

static void skip_line(int c) {
  while (c != '\n') c = uart_getc_block();
}

void loop(void) {
  if (!(UCSR0A & _BV(RXC0))) return;
  int c = UDR0;
  if (c == 'P') {
    int n = read_norm_line(uart_getc_block(), qbuf, 8, millis() + 1000UL);
    if (n == 3 && !memcmp(qbuf, "ing", 4)) uart_puts_P(PSTR("PONG\n"));
    return;
  }
  if (c == 'Q') {
    int n = uart_getc_block();
    if (n == ':') {
      int first = uart_getc_block();
      handle_question(parse_question(first));
    } else skip_line(n);
    return;
  }
  if (c == '!') {
    int n = read_norm_line(uart_getc_block(), qbuf, Q_BUF_LEN, millis() + 1000UL);
    if (n > 5 && !memcmp(qbuf, "mdel:", 5))
      mem_put(qbuf + 5, (uint8_t)(n - 5), "", 0);
    return;
  }
  handle_question(parse_question(c));
}

/*
 * uno_llm.ino -- UnoLM v5: mini J.A.R.V.I.S. on an Arduino Uno R3
 * (ATmega328P: 16 MHz, 32,256 B usable flash, 2,048 B SRAM, 1,024 B EEPROM).
 *
 * Bare-metal AVR firmware: no Arduino core, no String, no Serial buffers, no
 * heap.  Direct UART / Timer0 / Timer1 / ADC / EEPROM registers, -Os + LTO.
 * The 49,920-parameter quantized transformer and all 17 assistant subsystems
 * run on-chip.  The PC bridge is only a dumb execution/retrieval pipe for raw
 * primitives:  ?q <query> | ?def <word> | !mem save <line> | !mem find <kw> |
 * !sys | !clip | !act run <request> | !act <id> <arg> | ?word <term>.
 *
 * Serial protocol (115200 8N1):
 *   PC->Uno: PING\n  ->  PONG\n   (first PING also runs the startup briefing)
 *   PC->Uno: Q:<question>\n  ->  a: <answer>\n
 *   Timers fire unsolicited:   a: reminder: <message>.\n
 */
#include <avr/io.h>
#include <avr/pgmspace.h>
#include <avr/interrupt.h>
#include <string.h>
#include <util/delay.h>
#define VOCAB_USE_PACKED
#define VOCAB_FW_COMPACT
#include "vocab.h"
#include "model_weights.h"

#define D_MODEL MODEL_D
#define N_LAYERS MODEL_LAYERS
#define N_HEADS MODEL_HEADS
#define HEAD_DIM MODEL_HEAD_DIM
#define KV_DIM MODEL_KV_DIM
#define D_FF MODEL_FF
#define SEQ_LEN MODEL_SEQ_LEN
#define WROW MODEL_WROW

#define MAX_PROMPT 24
#define MAX_GEN 40                    /* up to 40 new tokens (context window still bounds it) */
#define Q_MAX 20
#define DYN_MAX 6
#define DYN_LEN 20
#define TIMER_N 4
#define TRIPLES 30
#define EE_TIMER_BASE (TRIPLES * 32)
#define CLARIFY_MARGIN 9
#define ANCHOR_MARGIN 600             /* chat anchors need top-1 margin >= 600, else ?q */
#define FACT_MAX 238                  /* max spoken fact chars; buffer is 240 B incl. NUL */
#define LOOKUP_MS 6000UL              /* ?q first-line wait: covers the 4-source waterfall */
#define IDLE_MS 45000UL
#define BUILD_ID 0x58                 /* EEPROM[1023]: last flashed firmware build (^0x80 = fresh question answered) */

/* ------------------------------------------------------------------ */
/* SRAM (static, zero heap)                                            */
/* ------------------------------------------------------------------ */
static int8_t kv_cache[N_LAYERS * SEQ_LEN * KV_DIM * 2];      /* 768 B */
static int8_t xbuf[D_MODEL], xnbuf[D_MODEL];                  /*  64 B */
struct Triple { uint16_t sh, rh, oh; uint8_t score, age; char obj[24]; };
static union {
  int32_t acc[D_MODEL];                                        /* 128 B */
  struct Triple rec;
  char buf[240];        /* 2-sentence ?q fact buffer (anchor + follower) */
} work;
static char ubuf[192];          /* shared raw/question/stream chunk buffer */
static uint16_t qtok[Q_MAX];    /* mapped question tokens, style first */
static char dyn[DYN_MAX][DYN_LEN];                            /* 120 B ring */
static uint8_t dyn_len[DYN_MAX], dyn_n, dyn_rr;
struct Timer { uint16_t rem; uint8_t active; char msg[12]; }; /* 15 B */
static struct Timer timers[TIMER_N];                          /* 64 B */
static char ctx_val[24], calc_buf[12];
static char scratch[92];        /* ?q follow-up build / pending run cmd / clipboard keywords */
static char m_q[44];            /* last ?q query (conversation memory) */
static uint16_t m_ans[8];       /* ring of hashes of the last up to 8 spoken fact sentences */
static uint8_t m_ans_i;
static uint16_t g_qkw[4]; static uint8_t g_qkw_n;
static uint8_t qn, ppos, ans_open, prev_digit, out_len;
static uint8_t conf_id, gen_flags;
static uint8_t host_net; static uint16_t host_cpu, host_ram; static int8_t host_bat;
static int16_t g_margin; static uint16_t g_ftok, g_fw;
static uint8_t warn_flags, g_qcnt;
static volatile uint32_t g_ms, g_ticks;
static uint32_t last_tick, last_act;
static uint8_t idle_done, boot_brief, g_fresh, g_vibe;
#define GF_CLARIFY 1
static const char L_A[] PROGMEM = "a: ";
static const char L_IS[] PROGMEM = " is ";
static const char L_NL[] PROGMEM = "\n";
static const char L_PCT[] PROGMEM = " percent. ";
static const char L_DEGC[] PROGMEM = " degrees celsius. voltage is ";
static const char L_CLIP[] PROGMEM = "clipboard empty.";
static const char L_DID[] PROGMEM = "okay. done.";
static const char L_CANT[] PROGMEM = "cannot do that.";
static const char L_TEMP[] PROGMEM = "temperature is ";
static const char W_BIG[] PROGMEM = "bigger";
static const char W_SMALL[] PROGMEM = "smaller";
static const char L_IDK[] PROGMEM = "i do not know.";
static const char L_BAT[] PROGMEM = "battery is ";
static const char W_WARN[] PROGMEM = "warning. ";
static const char L_DOT[] PROGMEM = ". ";
static const char W_MY[] PROGMEM = "my ";

/* ------------------------------------------------------------------ */
/* UART + clocks + EEPROM                                              */
/* ------------------------------------------------------------------ */
static void uart_init(void) {
  UCSR0A = _BV(U2X0); UCSR0B = _BV(RXEN0) | _BV(TXEN0);
  UCSR0C = _BV(UCSZ01) | _BV(UCSZ00); UBRR0 = 16;
}
static void uputc(char c) { while (!(UCSR0A & _BV(UDRE0))) {} UDR0 = c; }
static void uputs_P(const char *s) { char c; while ((c = (char)pgm_read_byte(s++))) uputc(c); }
static void uputs(const char *s) { while (*s) uputc(*s++); }
static uint8_t fmt_u16(char *b, uint16_t v);
static void uput_num(uint16_t v) { char b[5]; uint8_t n = fmt_u16(b, v); for (uint8_t i = 0; i < n; i++) uputc(b[i]); }
ISR(TIMER0_OVF_vect) { g_ms++; }
ISR(TIMER1_COMPA_vect) { g_ticks++; }
static void clock_init(void) {
  TCCR0A = 0; TCCR0B = _BV(CS01) | _BV(CS00); TIMSK0 = _BV(TOIE0);
  TCCR1A = 0; TCCR1B = _BV(WGM12) | _BV(CS12) | _BV(CS10); OCR1A = 15624; TIMSK1 = _BV(OCIE1A);
  sei();
}
static uint32_t millis(void) { uint32_t t; uint8_t s = SREG; cli(); t = g_ms; SREG = s; return t; }
static uint32_t ticks(void) { uint32_t t; uint8_t s = SREG; cli(); t = g_ticks; SREG = s; return t; }
static uint8_t past(uint32_t dl) { return (int32_t)(millis() - dl) >= 0; }
static uint8_t ee_read(uint16_t a) { while (EECR & _BV(EEPE)) {} EEAR = a; EECR |= _BV(EERE); return EEDR; }
static void ee_write(uint16_t a, uint8_t v) { while (EECR & _BV(EEPE)) {} EECR = 0; EEAR = a; EEDR = v; EECR |= _BV(EEMPE); EECR |= _BV(EEPE); }

/* ------------------------------------------------------------------ */
/* Integer transformer (bit-exact with sim_uno.py)                     */
/* ------------------------------------------------------------------ */
static int8_t nib_n(const uint8_t *arr, uint16_t idx) {
  uint8_t b = pgm_read_byte(arr + (idx >> 1));
  return (idx & 1) ? ((int8_t)b >> 4) : ((int8_t)(b << 4) >> 4);
}
static int32_t rshift_round(int32_t v, int8_t s) {
  if (s <= 0) { if (s < 0) return v << (-s); return v; }
  int32_t half = (int32_t)1 << (s - 1);
  return v >= 0 ? (v + half) >> s : -(((-v) + half) >> s);
}
static int8_t clamp8(int32_t v, int8_t lo, int8_t hi) { return v < lo ? lo : (v > hi ? hi : (int8_t)v); }
static uint16_t isqrt32(uint32_t n) {
  uint16_t lo = 0, hi = 1024;
  while (lo < hi) { uint16_t mid = (uint16_t)((lo + hi + 1) >> 1); if ((uint32_t)mid * mid <= n) lo = mid; else hi = (uint16_t)(mid - 1); }
  return lo;
}
static void rmsnorm(const int8_t *in, int8_t *out) {
  uint32_t sum = 0;
  for (uint8_t i = 0; i < D_MODEL; i++) { int8_t v = in[i]; sum += (uint16_t)((int16_t)v * v); }
  uint32_t u = (sum + (uint32_t)(D_MODEL / 2)) / (uint32_t)D_MODEL;
  if (!u) u = 1;
  { uint16_t rms4 = isqrt32(u << 6); int16_t factor = (int16_t)((32768u + (rms4 >> 1)) / rms4);
    for (uint8_t i = 0; i < D_MODEL; i++) out[i] = clamp8(rshift_round((int32_t)in[i] * factor, 8), -127, 127); }
}
static int16_t dot_row(const int8_t *in, const uint8_t *wrow) {
  int16_t acc = 0; const uint8_t *p = wrow; uint16_t buf = 0; uint8_t nb = 0;
  for (uint8_t i = 0; i < D_MODEL; i++) {
    if (nb < 3) { buf |= (uint16_t)(pgm_read_byte(p++) << nb); nb += 8; }
    int8_t w = (int8_t)((uint8_t)buf << 5) >> 5; buf >>= 3; nb -= 3;
    acc += (int16_t)in[i] * w;
  }
  return acc;
}
static int8_t lin_elem(const int8_t *in, const uint8_t *wrow, const uint8_t *sarr, uint16_t sidx, int8_t sh) {
  return clamp8(rshift_round(dot_row(in, wrow), (int8_t)(sh - nib_n(sarr, sidx))), -127, 127);
}
static int16_t dot_kv(const int8_t *q, const int8_t *base, uint16_t off) {
  int16_t acc = 0; for (uint8_t d = 0; d < KV_DIM; d++) acc += (int16_t)q[d] * base[off + d]; return acc;
}
static uint16_t attn_weight(int16_t delta, uint32_t gain) {
  uint32_t idx = ((uint32_t)delta * gain + 32768UL) >> 16, k = idx >> 5;
  if (k >= 17) return 0;
  { uint16_t w = pgm_read_word(&ATTN_LUT[idx & 31]); return k ? (uint16_t)((w + (1UL << (k - 1))) >> k) : w; }
}
static void forward_step(uint8_t pos, uint16_t tok) {
  {
    const uint8_t *tp = W_TOK + (uint16_t)tok * MODEL_EMB_ROW, *pp = W_POS + (uint16_t)pos * MODEL_POS_ROW;
    int8_t et = nib_n(TOK_SCALE, tok), ep = MODEL_E_POS, eb = et < ep ? et : ep;
    uint16_t bt = 0, bp = 0; uint8_t nt = 0, np = 0;
    if (MODEL_E_X < eb) eb = MODEL_E_X;
    for (uint8_t i = 0; i < D_MODEL; i++) {
#if MODEL_EMB_BITS == 1
      if (nt < 1) { bt = pgm_read_byte(tp++); nt = 8; }
      int16_t qt = (bt & 1) ? 1 : -1; bt >>= 1; nt -= 1;
#elif MODEL_EMB_BITS == 2
      if (nt < 2) { bt |= (uint16_t)(pgm_read_byte(tp++) << nt); nt += 8; }
      int16_t qt = (int16_t)(bt & 3) * 2 - 3; bt >>= 2; nt -= 2;
#else
      if (nt < 3) { bt |= (uint16_t)(pgm_read_byte(tp++) << nt); nt += 8; }
      int16_t qt = (int8_t)((uint8_t)bt << 5) >> 5; bt >>= 3; nt -= 3;
#endif
#if MODEL_POS_BITS == 1
      if (!np) { bp = pgm_read_byte(pp++); np = 8; }
      { int16_t qp = (bp & 1) ? 1 : -1; bp >>= 1; np--;
        xbuf[i] = clamp8(rshift_round(((int16_t)qt << (et - eb)) + (qp << (ep - eb)), (int8_t)(MODEL_E_X - eb)), -127, 127); }
#else
      if (np < 2) { bp |= (uint16_t)(pgm_read_byte(pp++) << np); np += 8; }
      xbuf[i] = clamp8(rshift_round(((int16_t)qt << (et - eb)) + (((int16_t)(bp & 3) * 2 - 3) << (ep - eb)), (int8_t)(MODEL_E_X - eb)), -127, 127);
      bp >>= 2; np -= 2;
#endif
    }
  }
  for (uint8_t li = 0; li < N_LAYERS; li++) {
    const LayerSpec *L = &LAYERS[li];
    int8_t *kbase = kv_cache + (uint16_t)li * SEQ_LEN * KV_DIM * 2, *vbase = kbase + (uint16_t)SEQ_LEN * KV_DIM;
    int8_t eq = (int8_t)pgm_read_byte(&L->eq), ek = (int8_t)pgm_read_byte(&L->ek);
    int8_t ev = (int8_t)pgm_read_byte(&L->ev), eh = (int8_t)pgm_read_byte(&L->eh);
    uint32_t gain = pgm_read_dword(&L->gain);
    const uint8_t *wq = (const uint8_t *)pgm_read_word(&L->wq), *wk = (const uint8_t *)pgm_read_word(&L->wk);
    const uint8_t *wv = (const uint8_t *)pgm_read_word(&L->wv), *wo = (const uint8_t *)pgm_read_word(&L->wo);
    const uint8_t *w1 = (const uint8_t *)pgm_read_word(&L->w1), *w2 = (const uint8_t *)pgm_read_word(&L->w2);
    const uint8_t *swq = (const uint8_t *)pgm_read_word(&L->swq), *swk = (const uint8_t *)pgm_read_word(&L->swk);
    const uint8_t *swv = (const uint8_t *)pgm_read_word(&L->swv), *swo = (const uint8_t *)pgm_read_word(&L->swo);
    const uint8_t *sw1 = (const uint8_t *)pgm_read_word(&L->sw1), *sw2 = (const uint8_t *)pgm_read_word(&L->sw2);
    rmsnorm(xbuf, xnbuf);
    for (uint8_t i = 0; i < D_MODEL; i++) work.buf[i] = (char)lin_elem(xnbuf, wq + (uint16_t)i * WROW, swq, i, (int8_t)(eq - MODEL_E_NORM));
    for (uint8_t i = 0; i < KV_DIM; i++) {
      kbase[(uint16_t)pos * KV_DIM + i] = lin_elem(xnbuf, wk + (uint16_t)i * WROW, swk, i, (int8_t)(ek - MODEL_E_NORM));
      vbase[(uint16_t)pos * KV_DIM + i] = lin_elem(xnbuf, wv + (uint16_t)i * WROW, swv, i, (int8_t)(ev - MODEL_E_NORM));
    }
    { uint16_t npos = (uint16_t)pos + 1;
      for (uint8_t h = 0; h < N_HEADS; h++) {
        const int8_t *qh = (const int8_t *)work.buf + (uint16_t)h * HEAD_DIM;
        int16_t maxdot = -32768; uint32_t sumw = 0; int32_t av[KV_DIM];
        for (uint16_t s = 0; s < npos; s++) { int16_t d = dot_kv(qh, kbase, (uint16_t)(s * KV_DIM)); if (d > maxdot) maxdot = d; }
        for (uint16_t s = 0; s < npos; s++) sumw += attn_weight((int16_t)(maxdot - dot_kv(qh, kbase, (uint16_t)(s * KV_DIM))), gain);
        for (uint8_t d = 0; d < KV_DIM; d++) av[d] = 0;
        for (uint16_t s = 0; s < npos; s++) {
          uint32_t p = ((uint32_t)attn_weight((int16_t)(maxdot - dot_kv(qh, kbase, (uint16_t)(s * KV_DIM))), gain) * 32768UL + (sumw >> 1)) / sumw;
          uint16_t off = (uint16_t)(s * KV_DIM);
          for (uint8_t d = 0; d < KV_DIM; d++) av[d] += (int32_t)p * vbase[off + d];
        }
        for (uint8_t d = 0; d < KV_DIM; d++) xnbuf[(uint16_t)h * HEAD_DIM + d] = clamp8(rshift_round(av[d], 15), -127, 127);
      } }
    for (uint8_t i = 0; i < D_MODEL; i++) xbuf[i] = clamp8((int16_t)xbuf[i] + lin_elem(xnbuf, wo + (uint16_t)i * WROW, swo, i, (int8_t)(MODEL_E_X - ev)), -127, 127);
    memset(work.acc, 0, sizeof(work.acc));
    rmsnorm(xbuf, xnbuf);
    for (uint16_t j = 0; j < D_FF; j++) {
      int8_t hj = lin_elem(xnbuf, w1 + (uint16_t)j * WROW, sw1, j, (int8_t)(eh - MODEL_E_NORM));
      if (hj < 0) hj = 0;
      if (hj) {
        const uint8_t *p = w2 + (uint16_t)j * WROW; uint16_t buf = 0; uint8_t nb = 0;
        for (uint8_t i = 0; i < D_MODEL; i++) {
          if (nb < 3) { buf |= (uint16_t)(pgm_read_byte(p++) << nb); nb += 8; }
          int8_t w = (int8_t)((uint8_t)buf << 5) >> 5; buf >>= 3; nb -= 3;
          work.acc[i] += (int16_t)hj * w;
        }
      }
    }
    for (uint8_t i = 0; i < D_MODEL; i++) xbuf[i] = clamp8((int16_t)xbuf[i] + clamp8(rshift_round(work.acc[i], (int8_t)(MODEL_E_X - (eh + (int8_t)nib_n(sw2, i)))), -127, 127), -127, 127);
  }
}
static uint16_t predict_next(void) {
  rmsnorm(xbuf, xnbuf);
  int16_t best = -32768, second = -32768; uint16_t bid = EOS_ID;
  for (uint16_t v = 0; v < MODEL_VOCAB; v++) {
    int16_t s;
#if MODEL_EMB_BITS == 1
    { const uint8_t *tp = W_TOK + (uint16_t)v * MODEL_EMB_ROW; uint16_t bt = 0; uint8_t nt = 0; int16_t dot = 0;
      for (uint8_t i = 0; i < D_MODEL; i++) {
        if (!nt) { bt = pgm_read_byte(tp++); nt = 8; }
        dot += (int16_t)xnbuf[i] * ((bt & 1) ? 1 : -1); bt >>= 1; nt--;
      }
      s = (int16_t)rshift_round(dot, (int8_t)(MODEL_E_X - nib_n(TOK_SCALE, v))); }
#elif MODEL_EMB_BITS == 2
    { const uint8_t *tp = W_TOK + (uint16_t)v * MODEL_EMB_ROW; uint16_t bt = 0; uint8_t nt = 0; int16_t dot = 0;
      for (uint8_t i = 0; i < D_MODEL; i++) {
        if (nt < 2) { bt |= (uint16_t)(pgm_read_byte(tp++) << nt); nt += 8; }
        dot += (int16_t)xnbuf[i] * ((int16_t)(bt & 3) * 2 - 3); bt >>= 2; nt -= 2;
      }
      s = (int16_t)rshift_round(dot, (int8_t)(MODEL_E_X - nib_n(TOK_SCALE, v))); }
#else
    s = (int16_t)rshift_round(dot_row(xnbuf, W_TOK + (uint16_t)v * WROW), (int8_t)(MODEL_E_X - nib_n(TOK_SCALE, v)));
#endif
    if (s > best) { second = best; best = s; bid = v; } else if (s > second) second = s;
  }
  g_margin = best - second;
  return bid;
}


/* ------------------------------------------------------------------ */
/* Vocabulary (5-bit packed alpha stream) + stemmer + fuzzy skeleton   */
/* ------------------------------------------------------------------ */
static uint8_t vread(uint16_t *bp) {
  uint16_t bit = *bp; uint8_t sh = (uint8_t)(bit & 7);
  uint8_t c = (uint8_t)(pgm_read_byte(VOCAB_PACKED + (bit >> 3)) >> sh);
  if (sh > 3) c |= (uint8_t)(pgm_read_byte(VOCAB_PACKED + (bit >> 3) + 1) << (8 - sh));
  *bp = (uint16_t)(bit + 5); return (uint8_t)(c & 31);
}
static int16_t alpha_rank(uint16_t id) { return (id >= VOCAB_ALPHA_BASE && id < VOCAB_ALPHA_BASE + VOCAB_ALPHA_COUNT) ? (int16_t)(id - VOCAB_ALPHA_BASE) : -1; }
static uint16_t alpha_id(uint16_t r) { return (uint16_t)(r + VOCAB_ALPHA_BASE); }
static int8_t special_index(uint16_t id) { return (id >= 3 && id <= VOCAB_SPECIAL_COUNT + 2) ? (int8_t)(id - 3) : -1; }
static uint16_t lookup_word(const char *w, uint8_t len) {
  { uint16_t bp = 0;
    for (uint16_t r = 0; r < VOCAB_ALPHA_COUNT; r++) {
      uint8_t j = 0, c; bool ok = true;
      while ((c = vread(&bp)) != 0) { if (j >= len || w[j] != (char)('a' + c - 1)) ok = false; j++; }
      if (ok && j == len) return alpha_id(r);
    } }
  return UNK_ID;
}
static uint16_t lookup_wordP(const char *pw, uint8_t len) {
  char b[8]; if (len > 7) return UNK_ID;
  for (uint8_t i = 0; i < len; i++) b[i] = (char)pgm_read_byte(pw + i);
  return lookup_word(b, len);
}
static uint16_t stem_try(const char *w, uint8_t k, char add) {
  char b[14]; if (k > 13) k = 13; memcpy(b, w, k); if (add) b[k++] = add; return lookup_word(b, k);
}
/* suffix stemmer: s es ed ing ly er ies (order/semantics mirror gen_v5_data.py) */
static const char SUFS[] PROGMEM = "s\0\0es\0\0ed\0e\0ing\0e\0ly\0\0er\0\0ies\0y\0";
static uint16_t lookup_stem(const char *w, uint8_t n) {
  const char *p = SUFS;
  while (pgm_read_byte(p)) {
    uint8_t l = 0; while (pgm_read_byte(p + l)) l++;
    { uint8_t fl = pgm_read_byte(p + l + 1);
      if (n > l + 1 && (l != 1 || w[n - 2] != 's') && !memcmp_P(w + n - l, p, l)) {
        uint8_t cut = (uint8_t)(n - l);
        uint16_t id = stem_try(w, cut, (char)fl);
        if (id != UNK_ID) return id;
        if (fl && fl != 'y') { id = stem_try(w, cut, 0); if (id != UNK_ID) return id; }
      }
      p += l + 2; }
  }
  return UNK_ID;
}
/* ------------------------------------------------------------------ */
/* Small text helpers                                                  */
/* ------------------------------------------------------------------ */
static uint8_t is_word(char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'); }
static uint8_t swP(const char *s, const char *p, uint8_t n) { return !memcmp_P(s, p, n); }
static int8_t find_subP(const char *s, const char *pw) {
  uint8_t pl = 0; while (pgm_read_byte(pw + pl)) pl++;
  for (uint8_t i = 0; s[i]; i++) {
    uint8_t j = 0; while (j < pl && s[i + j] == (char)pgm_read_byte(pw + j)) j++;
    if (j == pl) return (int8_t)i;
  }
  return -1;
}
static uint8_t fmt_u16(char *b, uint16_t v) {
  char t[5]; uint8_t n = 0, m = 0;
  do { t[n++] = (char)('0' + v % 10); v /= 10; } while (v);
  while (n) b[m++] = t[--n]; return m;
}
/* ------------------------------------------------------------------ */
/* Contraction / slang normalizer                                      */
/* ------------------------------------------------------------------ */
static void norm_q(const char *raw, uint8_t *style) {
  uint8_t i = 0, n = 0, let = 0, cap = 0, bang = 0, pend = 0, lp = 0;
  for (; raw[i]; ) {
    char c = raw[i], lc = c | 32;
    if ((lc >= 'a' && lc <= 'z') || c == '\'') {
      uint8_t wl = 0;
      while (raw[i]) { char d = raw[i] | 32; if (d >= 'a' && d <= 'z') { let++; if (raw[i] >= 'A' && raw[i] <= 'Z') cap++; if (n < 93) { if (!wl && pend && n) ubuf[n++] = ' '; if (n < 93) ubuf[n++] = d; } wl++; i++; } else if (raw[i] == '\'') i++; else break; }
      if (!wl) continue;
      pend = 1; lp = 0; continue;
    }
    if (c >= '0' && c <= '9') {
      if (pend && n && n < 93) ubuf[n++] = ' ';
      pend = 0;
      do { if (n < 93) ubuf[n++] = c; i++; c = raw[i]; } while (c >= '0' && c <= '9');
      pend = 1; lp = 0; continue;
    }
    i++;
    if (c == '+' || c == '-' || c == '*' || c == '/' || c == '%' || c == '^') { if (pend && n && n < 93) ubuf[n++] = ' '; if (n < 93) ubuf[n++] = c; pend = 1; lp = 0; }
    else if (c == '?' || c == '.' || c == ',' || c == '!') { if (c == '!') bang++; if (lp != c && n < 93) ubuf[n++] = c; lp = (uint8_t)c; if (c == '.' || c == ',') pend = 0; }
    else if (c == ' ' || c == '\t') { pend = n > 0; lp = 0; }
  }
  ubuf[n] = 0;
  { uint8_t wr = 0, inw = 0;
    for (uint8_t k = 0; k < n; k++) { uint8_t w = is_word(ubuf[k]); if (w && !inw) wr++; inw = w; }
    if (bang >= 2 || (bang && let >= 4 && cap * 2 >= let)) *style = VOCAB_HYPE_ID;
    else *style = (wr <= 3 || i <= 12) ? VOCAB_TERSE_ID : VOCAB_CASUAL_ID; }
}

/* ------------------------------------------------------------------ */
/* Dynamic slot binder + focus stack                                   */
/* ------------------------------------------------------------------ */
static uint8_t dyn_bind(const char *w, uint8_t len) {
  if (len > DYN_LEN - 1) len = DYN_LEN - 1;
  for (uint8_t i = 0; i < dyn_n; i++) if (dyn_len[i] == len && !memcmp(dyn[i], w, len)) return i;
  { uint8_t k = dyn_n < DYN_MAX ? dyn_n++ : (dyn_rr = (uint8_t)((dyn_rr + 1) % DYN_MAX));
    memcpy(dyn[k], w, len); dyn[k][len] = 0; dyn_len[k] = len; return k; }
}
static uint16_t role_tok(const char *w, uint8_t len, uint8_t slot) {
  if ((len > 4 && !memcmp_P(w + len - 3, PSTR("ing"), 3)) || (len > 3 && !memcmp_P(w + len - 2, PSTR("ed"), 2))) return VOCAB_VERB_ID;
  if (len > 3 && !memcmp_P(w + len - 2, PSTR("ly"), 2)) return VOCAB_ADJ_ID;
  return (slot & 1) ? VOCAB_NOUN1_ID : VOCAB_NOUN0_ID;
}
/* ------------------------------------------------------------------ */
/* Question mapping: tokenizer + stem + fuzzy + <dynN>+role + pronouns */
/* ------------------------------------------------------------------ */
static void qpush(uint16_t id) { if (qn < Q_MAX) qtok[qn++] = id; }
static void map_question(uint8_t style) {
  qn = 0; qpush(style); dyn_n = 0; dyn_rr = 0;
  for (uint8_t i = 0; ubuf[i]; ) {
    char c = ubuf[i];
    if (is_word(c)) {
      uint8_t j = i; while (ubuf[j] && is_word(ubuf[j])) j++;
      { uint8_t len = (uint8_t)(j - i), dig = 1;
        for (uint8_t k = 0; k < len; k++) if (ubuf[i + k] < '0' || ubuf[i + k] > '9') dig = 0;
        if (dig) { for (uint8_t k = 0; k < len; k++) qpush((uint16_t)(VOCAB_DIGIT0_ID + ubuf[i + k] - '0')); }
        else { uint16_t id = lookup_word(ubuf + i, len);
          if (id == UNK_ID) id = lookup_stem(ubuf + i, len);
          if (id != UNK_ID) qpush(id);
          else { uint8_t k = dyn_bind(ubuf + i, len); qpush((uint16_t)(VOCAB_DYN0_ID + k)); qpush(role_tok(dyn[k], dyn_len[k], k)); } } }
      i = (uint8_t)j; continue;
    }
    { static const char P[] PROGMEM = "?.,:!"; uint8_t k = 0;
      while (k < 5 && (char)pgm_read_byte(P + k) != c) k++;
      if (k < 5) qpush((uint16_t)(3 + k)); }
    i++;
  }
}

/* ------------------------------------------------------------------ */
/* Self-sense: ADC8 die temp, 1.1V bandgap rail, free RAM, uptime      */
/* ------------------------------------------------------------------ */
static uint16_t adc10(uint8_t mux) { ADMUX = mux; ADCSRA |= _BV(ADSC); while (ADCSRA & _BV(ADSC)) {} return ADC; }
static int16_t sense_temp(void) {
  uint8_t m = _BV(REFS1) | _BV(REFS0) | _BV(MUX3);                  /* ADC8 against 1.1V */
  ADMUX = m;
  _delay_ms(5);
  adc10(m);
  return (int16_t)((((int16_t)adc10(m) - 324) * 50) / 61);
}
static uint16_t sense_mv(void) {
  uint16_t a;
  adc10(_BV(REFS0) | 0x0E);                                          /* 1.1V bandgap vs AVcc */
  a = adc10(_BV(REFS0) | 0x0E);
  return a ? (uint16_t)(1125300UL / a) : 0;
}
extern char __bss_end;
static uint16_t free_ram(void) { char probe; return (uint16_t)((uint16_t)&probe - (uint16_t)&__bss_end); }

/* ------------------------------------------------------------------ */
/* Unified token -> text (normal decode + slot hydration)              */
/* ------------------------------------------------------------------ */
static uint8_t scpy(char *b, const char *s, uint8_t n) { uint8_t m = 0; while (m < n && s[m]) { b[m] = s[m]; m++; } return m; }
static uint8_t tok_text(uint16_t tok, char *b) {
  uint8_t n = 0;
  if (tok >= VOCAB_DYN0_ID && tok < VOCAB_DYN0_ID + DYN_MAX) return scpy(b, dyn[tok - VOCAB_DYN0_ID], 23);
  if (tok >= VOCAB_DIGIT0_ID && tok < VOCAB_DIGIT0_ID + 10) { b[0] = (char)('0' + tok - VOCAB_DIGIT0_ID); return 1; }
  if (tok >= 3 && tok <= 7) { static const char P[] PROGMEM = "?.,:!"; b[0] = (char)pgm_read_byte(P + tok - 3); return 1; }
  { int16_t r = alpha_rank(tok); uint16_t bp = 0; uint8_t c;
    if (r < 0) return 0;
    while (r--) while (vread(&bp)) {}
    while ((c = vread(&bp)) && n < 23) b[n++] = (char)('a' + c - 1);
    return n; }
}

/* ------------------------------------------------------------------ */
/* Output: balanced-delimiter emitter                                  */
/* ------------------------------------------------------------------ */
static void bal_putc(char c) {
  if (!ans_open) { uputs_P(L_A); ans_open = 1; }
  uputc(c); out_len++;
}
static void ans_flush(void) {
  if (ans_open) { uputc('\n'); ans_open = 0; }
  prev_digit = 0; out_len = 0;
}
static void direct_answer_P(const char *p) { uputs_P(L_A); char c; while ((c = (char)pgm_read_byte(p++))) uputc(c); uputc('\n'); }
static void clarify_answer(void) { if (ans_open) { uputc('\n'); ans_open = 0; } direct_answer_P(PSTR("what do you mean?")); }
static void emit_tok(uint16_t tok) {
  char b[24]; uint8_t n, is_digit = (tok >= VOCAB_DIGIT0_ID && tok < VOCAB_DIGIT0_ID + 10);
  if (tok <= UNK_ID) return;
  if (tok >= 13 && out_len && !(is_digit && prev_digit)) bal_putc(' ');
  n = tok_text(tok, b);
  for (uint8_t i = 0; i < n; i++) bal_putc(b[i]);
  prev_digit = is_digit;
}

/* ------------------------------------------------------------------ */
/* Generation (scratchpad, style, clarify)                             */
/* ------------------------------------------------------------------ */
static uint8_t generate(uint8_t pre) {   /* pre=1: first token already predicted (g_ftok/g_margin) */
  uint8_t gen = 0;
  gen_flags = 0; ans_open = 0; prev_digit = 0; out_len = 0;
  while (ppos < SEQ_LEN && gen < MAX_GEN) {
    uint16_t tok = pre ? g_ftok : predict_next();
    pre = 0;
    if (tok == EOS_ID) break;
    gen++;
    if (tok == VOCAB_CLARIFY_ID) { gen_flags |= GF_CLARIFY; break; }
    if (tok < VOCAB_THINK_ID || tok > VOCAB_HYPE_ID) emit_tok(tok);   /* skip think/plan/scratchpad/style tokens */
    forward_step(ppos, tok); ppos++;
  }
  return gen_flags;
}

/* ------------------------------------------------------------------ */
/* EEPROM knowledge graph: 30 x 32 B triples + 64 B timer journal      */
/* ------------------------------------------------------------------ */
static uint16_t hash_add(uint16_t h, uint8_t c) { return (uint16_t)((h << 5) + h + c); }
static uint16_t hash_span(const char *s, uint8_t len) {
  uint16_t h = 5381; uint8_t pend = 0;
  for (uint8_t i = 0; i < len; i++) {
    char c = s[i];
    if (is_word(c)) { if (pend) { h = hash_add(h, ' '); pend = 0; } h = hash_add(h, (uint8_t)c); } else pend = 1;
  }
  return h;
}
static void tri_read(uint8_t idx) { uint8_t *d = (uint8_t *)&work.rec; uint16_t b = (uint16_t)idx * 32; for (uint8_t i = 0; i < 32; i++) d[i] = ee_read((uint16_t)(b + i)); }
static void tri_write(uint8_t idx) { const uint8_t *d = (const uint8_t *)&work.rec; uint16_t b = (uint16_t)idx * 32; for (uint8_t i = 0; i < 32; i++) ee_write((uint16_t)(b + i), d[i]); }
static uint8_t tri_valid(void) { return work.rec.score != 0 && work.rec.score != 0xFF; }
static void tri_put(uint8_t idx, uint16_t sh, uint16_t rh, uint16_t oh, const char *obj, uint8_t olen) {
  work.rec.sh = sh; work.rec.rh = rh; work.rec.oh = oh; work.rec.score = 1; work.rec.age = 0;
  memset(work.rec.obj, 0, 24); memcpy(work.rec.obj, obj, olen); tri_write(idx);
}
static uint8_t g_evrr;                          /* round-robin eviction cursor when the graph is full */
static void graph_store(uint16_t sh, uint16_t rh, uint16_t oh, const char *obj, uint8_t olen) {
  uint8_t fi = 0xFF;
  if (olen > 23) olen = 23;
  for (uint8_t i = 0; i < TRIPLES; i++) {
    tri_read(i);
    if (!tri_valid()) { if (fi == 0xFF) fi = i; continue; }
    if (work.rec.sh == sh && work.rec.rh == rh) { tri_put(i, sh, rh, oh, obj, olen); return; }
  }
  if (fi == 0xFF) { fi = g_evrr; if (++g_evrr >= TRIPLES) g_evrr = 0; }   /* full: round-robin, never overwrite the same slot twice */
  tri_put(fi, sh, rh, oh, obj, olen);
}
static uint8_t rec_lab, rec_st, rec_sl;
static char rec_obj2[24];
static uint8_t tri_find(uint16_t sh, uint16_t rh) {
  for (uint8_t t = 0; t < TRIPLES; t++) {
    tri_read(t);
    if (tri_valid() && work.rec.sh == sh && (!rh || work.rec.rh == rh)) return t;
  }
  return 0xFF;
}
static uint8_t graph_recall(void) {
  uint16_t hi = 46606, his = 30785;
  uint8_t has_i = has_tok(VW_MY) || has_tok(VW_I), hit = 0xFF, p, e, e2, q;
  for (uint8_t L = 2; L && hit == 0xFF; L--) {
    for (p = 0; ubuf[p] && hit == 0xFF; p = e) {
      while (ubuf[p] && !is_word(ubuf[p])) p++;
      if (!ubuf[p]) break;
      for (e = p; ubuf[e] && is_word(ubuf[e]); e++) {}
      e2 = e;
      if (L == 2) {
        for (q = e; ubuf[q] && !is_word(ubuf[q]); q++) {}
        if (!is_word(ubuf[q])) continue;
        for (; ubuf[q] && is_word(ubuf[q]); q++) {}
        e2 = q;
      }
      { uint16_t h = hash_span(ubuf + p, (uint8_t)(e2 - p));
        hit = tri_find(h, his);
        if (hit != 0xFF) rec_lab = 0;
        else if (has_i) { hit = tri_find(hi, h); if (hit != 0xFF) rec_lab = (ubuf[p] == 'l' && ubuf[e - 1] == 'e') ? 2 : 1; }
        if (hit != 0xFF) { rec_st = p; rec_sl = (uint8_t)(e2 - p); } }
    }
  }
  if (hit == 0xFF && qtok[1] == VW_WHO && qtok[2] == VW_AM && qtok[3] == VW_I) { hit = tri_find(hi, 3142); if (hit != 0xFF) { rec_lab = 3; rec_sl = 7; } }
  if (hit == 0xFF) return 0;
  tri_read(hit);
  rec_obj2[0] = 0;
  { uint16_t oh = work.rec.oh;
    memcpy(ctx_val, work.rec.obj, 24);
    for (uint8_t t = 0; t < TRIPLES; t++) {
      tri_read(t);
      if (tri_valid() && work.rec.sh == oh && work.rec.rh == his) { memcpy(rec_obj2, work.rec.obj, 24); return 2; }
    }
    return 1; }
}
/* ------------------------------------------------------------------ */
/* Timers: Timer1 1 Hz + 64 B EEPROM journal (4 x 16 B)                 */
/* ------------------------------------------------------------------ */
static void timer_save(uint8_t i) {
  const uint8_t *d = (const uint8_t *)&timers[i]; uint16_t base = (uint16_t)(EE_TIMER_BASE + i * 15);
  for (uint8_t k = 0; k < 15; k++) ee_write((uint16_t)(base + k), d[k]);
}
static void timer_load(void) {
  for (uint8_t i = 0; i < TIMER_N; i++) {
    uint8_t *d = (uint8_t *)&timers[i]; uint16_t base = (uint16_t)(EE_TIMER_BASE + i * 15);
    for (uint8_t k = 0; k < 15; k++) d[k] = ee_read((uint16_t)(base + k));
    timers[i].msg[11] = 0;
    if (timers[i].active != 1 || !timers[i].rem) timers[i].active = 0;
  }
}
static uint8_t timer_add(uint16_t secs, const char *msg, uint8_t mlen) {
  for (uint8_t i = 0; i < TIMER_N; i++) {
    if (timers[i].active) continue;
    if (mlen > 11) mlen = 11;
    timers[i].rem = secs; timers[i].active = 1;
    memcpy(timers[i].msg, msg, mlen); timers[i].msg[mlen] = 0;
    timer_save(i); return 1;
  }
  return 0;
}
static void timer_tick(void) {
  uint32_t now = ticks(), d = now - last_tick;
  if (!d) return;
  last_tick = now;
  for (uint8_t i = 0; i < TIMER_N; i++) {
    if (!timers[i].active) continue;
    if (timers[i].rem <= d) {
      timers[i].active = 0; timer_save(i);
      uputs_P(PSTR("a: reminder: ")); uputs(timers[i].msg); uputc('.'); uputs_P(L_NL);
    } else timers[i].rem -= (uint16_t)d;
  }
}
/* parse decimal digits at ubuf[*ip] -> value; *nd = digit count (0 = none) */
static uint16_t rdnum(uint8_t *ip, uint8_t *nd) {
  uint16_t v = 0; uint8_t n = 0, i = *ip;
  while (ubuf[i] >= '0' && ubuf[i] <= '9') { v = (uint16_t)(v * 10 + (ubuf[i] - '0')); n++; i++; }
  *ip = i; *nd = n; return v;
}
/* ------------------------------------------------------------------ */
/* Numeric comparison: "is <a> bigger/smaller than <b>?" -> yes/no      */
/* ------------------------------------------------------------------ */
static uint8_t try_cmp(void) {
  uint8_t i = 3, sm = 0, nd; uint16_t a, b;
  if (!swP(ubuf, PSTR("is "), 3)) return 0;
  a = rdnum(&i, &nd); if (!nd) return 0;
  while (ubuf[i] == ' ') i++;
  if (swP(ubuf + i, W_BIG, 6)) i = (uint8_t)(i + 6);
  else if (swP(ubuf + i, W_SMALL, 7)) { sm = 1; i = (uint8_t)(i + 7); }
  else return 0;
  while (ubuf[i] && (ubuf[i] < '0' || ubuf[i] > '9')) i++;
  b = rdnum(&i, &nd); if (!nd) return 0;
  if (ubuf[i] && ubuf[i] != '?') return 0;
  uputs_P(L_A);
  if (a == b) { uputs_P(PSTR("no.")); uputs_P(L_NL); return 1; }
  uputs_P((a > b) != sm ? PSTR("yes") : PSTR("no")); uputs_P(L_DOT);
  uput_num(a); uputs_P(L_IS); uputs_P(a > b ? W_BIG : W_SMALL); uputs_P(PSTR(" than "));
  uput_num(b); uputc('.'); uputs_P(L_NL); return 1;
}

/* ------------------------------------------------------------------ */
/* Math co-processor: single-pass precedence-climbing evaluator        */
/* ------------------------------------------------------------------ */
/* word operators: plus +, minus -, times *, divided /, percent %, power ^ */
static char op_of(const char *w, uint8_t l) {
  char c = w[0];
  if (c == 'p') return l == 4 ? '+' : l == 5 ? '^' : l == 7 ? '%' : 0;
  if (c == 'm') return l == 5 ? '-' : 0;
  if (c == 't') return l == 5 ? '*' : 0;
  if (c == 'd') return l == 7 ? '/' : 0;
  return 0;
}
static uint8_t math_big(void) { direct_answer_P(PSTR("that is too big.")); return 1; }
static uint8_t try_math(void) {
  int32_t a = 0, t = 0; char op = '+'; uint8_t i = 0, n = 0, k;
  while (ubuf[i] && (ubuf[i] < '0' || ubuf[i] > '9')) i++;
  for (;;) {
    uint16_t x; uint8_t nd;
    while (ubuf[i] == ' ' || ubuf[i] == ',') i++;
    x = rdnum(&i, &nd);
    if (!nd || nd > 4 || x > 6553) return 0;
    x = (uint16_t)(x * 10);
    if (op == '+' || op == '-') { a += t; t = op == '+' ? (int32_t)x : -(int32_t)x; }
    else if (op == '*') { if (t > 100000L || t < -100000L) return math_big(); t = (t * x) / 10; }
    else if (op == '/') { if (!x) { direct_answer_P(PSTR("cannot divide by zero.")); return 1; } t = (t * 10) / x; }
    else if (op == '%') { if (x < 10) return 0; t = ((t / 10) % (x / 10)) * 10; }
    else { int32_t e = x / 10, r = 10; while (e--) { if (r > 655359L) return math_big(); r = (r * t) / 10; } t = r; }
    while (ubuf[i] == ' ' || ubuf[i] == ',') i++;
    if (!ubuf[i] || ubuf[i] == '?' || ubuf[i] == ':' || ubuf[i] == '.') break;
    if (ubuf[i] >= 'a' && ubuf[i] <= 'z') { k = i; while (ubuf[k] >= 'a' && ubuf[k] <= 'z') k++; op = op_of(ubuf + i, (uint8_t)(k - i)); i = k; }
    else { op = ubuf[i]; if (op != '+' && op != '-' && op != '*' && op != '/' && op != '%' && op != '^') return 0; i++; }
    if (!op) return 0;
    n++;
    while (ubuf[i] == ' ') i++;
    if (op == '/' && ubuf[i] == 'b' && ubuf[i + 1] == 'y') { i += 2; while (ubuf[i] == ' ') i++; }
    if (!ubuf[i]) return 0;
  }
  if (!n) return 0;
  { int32_t r = a + t; uint8_t p = 0;
    if (r > 655359L || r < -655359L) return math_big();
    if (r < 0) { calc_buf[p++] = '-'; r = -r; }
    p = (uint8_t)(p + fmt_u16(calc_buf + p, (uint16_t)(r / 10)));
    if (r % 10) { calc_buf[p++] = '.'; calc_buf[p++] = (char)('0' + r % 10); }
    calc_buf[p] = 0; }
  uputs_P(PSTR("a: the answer is ")); uputs(calc_buf); uputc('.'); uputs_P(L_NL);
  return 1;
}

/* ------------------------------------------------------------------ */
/* Streamed text -> sliding vocab token window -> keyword triple       */
/* ------------------------------------------------------------------ */
/* ------------------------------------------------------------------ */
/* PC primitive I/O                                                    */
/* ------------------------------------------------------------------ */
static int16_t rl(char *dst, uint8_t max, uint32_t dl) {
  uint8_t n = 0; int c = -1;
  for (;;) {
    if (c < 0) { while (!(UCSR0A & _BV(RXC0))) { if (past(dl)) { dst[n] = 0; return -1; } } c = UDR0; }
    if (c == '\n') { dst[n] = 0; return (int16_t)n; }
    if (c != '\r' && n < max - 1) dst[n++] = (char)c;
    c = -1;
  }
}
static uint8_t d2(const char *p) { return (uint8_t)((p[0] - '0') * 10 + (p[1] - '0')); }
static uint8_t parse_sys(void) {
  if (!swP(ubuf, PSTR("CPU:"), 4)) return 0;
  host_cpu = d2(ubuf + 4); host_ram = d2(ubuf + 11);
  host_bat = (ubuf[18] == '-') ? (int8_t)-1 : (int8_t)d2(ubuf + 18);
  host_net = (ubuf[25] == '1');
  return 1;
}
static uint8_t pc_get_sys(void) { uputs_P(PSTR("!sys\n")); if (rl(ubuf, 64, millis() + 2500) <= 0) return 0; return parse_sys(); }
static uint8_t pc_run(void) {          /* scratch holds the approved run request */
  uputs_P(PSTR("!act run ")); uputs(scratch); uputc('\n');
  if (rl(ubuf, 16, millis() + 3000) < 2) return 0;
  return ubuf[0] == 'o' && ubuf[1] == 'k';
}

/* ------------------------------------------------------------------ */
/* On-chip token router, ?q research scorer, conversation memory       */
/* ------------------------------------------------------------------ */
/* STOPB (36-byte stop-word bitmap) is generated in vocab.h by gen_vocab.py */
static const uint16_t QTAB[] PROGMEM = {
  VW_WHO, VW_WHAT, VW_WHEN, VW_WHERE, VW_WHY, VW_HOW, VW_WHICH, VW_EXPLAIN,
  VW_DEFINE, VW_TELL, VW_IS, VW_ARE, VW_CAN, VW_DOES, VW_DID, VW_DO, VW_WILL,
};
#define NQTAB 17
static uint8_t in_tab(const uint16_t *tbl, uint16_t n, uint16_t h) { for (uint16_t i = 0; i < n; i++) if (pgm_read_word(tbl + i) == h) return 1; return 0; }
static uint8_t has_tok(uint16_t id) { for (uint8_t i = 1; i < qn; i++) if (qtok[i] == id) return 1; return 0; }
static uint8_t is_stop(uint16_t id) {
  if (id < VOCAB_ALPHA_BASE || id >= VOCAB_ALPHA_BASE + VOCAB_ALPHA_COUNT) return 0;
  { uint16_t r = (uint16_t)(id - VOCAB_ALPHA_BASE);   /* 16-bit: alpha indices reach 287 */
    return (pgm_read_byte(&STOPB[r >> 3]) >> (r & 7)) & 1; }
}
static uint8_t build_query_to(char *dst) {
  uint8_t m = 0; g_qcnt = 0;
  for (uint8_t i = 1; i < qn && m < 40; i++) {
    uint16_t t = qtok[i]; char b[24];
    if (t <= 7 || (t >= 21 && t <= 24) || is_stop(t)) continue;
    { uint8_t n = tok_text(t, b);
      if (m) dst[m++] = ' ';
      for (uint8_t k = 0; k < n && m < 41; k++) dst[m++] = b[k];
      g_qcnt++; } }
  dst[m] = 0;
  return m;
}
static uint8_t build_query(void) { return build_query_to(m_q); }
static uint8_t follow_kind(void) {
  if (!m_q[0]) return 0;
  if (qtok[1] == VW_WHAT && qtok[2] == VW_ABOUT) return 2;
  if ((qtok[1] == VW_TELL && qtok[2] == VW_ME && qtok[3] == VW_MORE) || (qtok[1] == VW_MORE && qn <= 4) || (qtok[1] == VW_WHY && qn <= 3)) return 1;
  if (qn <= 8 && (find_subP(ubuf, PSTR("another")) >= 0 || find_subP(ubuf, PSTR("something else")) >= 0)) return 1;  /* brainstorming: "another one?", "something else" */
  if (has_tok(VW_WEATHER) || has_tok(VW_TIME) || has_tok(VW_DAY) || find_subP(ubuf, PSTR("date")) >= 0) return 0;  /* fresh question, not a pronoun follow-up */
  return (has_tok(VW_IT) || has_tok(VW_THAT) || has_tok(VW_THEY) || has_tok(VW_THEM)) ? 3 : 0;
}
/* Follow-up query merge (on-chip conversation memory):
   fk 2 "what about X?": previous leading word + X   (capital + japan)
   fk 3 pronoun "how old is it?": X + last two words of the previous query (old + eiffel tower)
   The fresh content query stays in scratch[0..] so fk 2 can retry it alone. */
static uint8_t follow_query(uint8_t fk) {
  uint8_t olen = 0, nlen, m = 0, k;
  for (; olen < 43 && m_q[olen]; olen++) scratch[44 + olen] = m_q[olen];
  scratch[44 + olen] = 0;
  nlen = build_query_to(scratch);
  if (!nlen) {                                   /* no content words: repeat the previous query */
    for (k = 0; k <= olen; k++) m_q[k] = scratch[44 + k];
    return olen != 0;
  }
  if (fk == 2) {                                 /* previous leading word + fresh query */
    uint8_t h = 0; while (h < olen && scratch[44 + h] != ' ') h++;
    if (h < olen) { for (k = 0; k < h && m < 40; k++) m_q[m++] = scratch[44 + k]; m_q[m++] = ' '; }
    for (k = 0; k < nlen && m < 41; k++) m_q[m++] = scratch[k];
  } else {                                       /* fresh query + last two words of previous query */
    uint8_t st = 0, w = 0;
    for (k = olen; k > 0; k--) if (scratch[43 + k] == ' ') { if (++w == 2) { st = k; break; } }
    for (k = 0; k < nlen && m < 40; k++) m_q[m++] = scratch[k];
    m_q[m++] = ' ';
    for (k = st; k < olen && m < 41; k++) m_q[m++] = scratch[44 + k];
  }
  m_q[m] = 0;
  return 1;
}
static uint8_t is_term(char c) { return c == '.' || c == '!' || c == '?'; }
/* Clean ending for work.buf[0..len): a complete sentence is kept as is; if the
   text was cut inside a sentence (buffer full), end at the last sentence mark,
   else turn the last clause mark (',' ';' ':') into '.', else cut at a space. */
static uint8_t fact_finish(uint8_t len) {
  uint8_t i, t = 0, c = 0;
  if (!len) return 0;
  if (is_term(work.buf[len - 1])) { work.buf[len] = 0; return len; }
  for (i = 1; i <= len; i++) {
    char ch = work.buf[i - 1], nx = i < len ? work.buf[i] : 0;
    if (nx && nx != ' ' && nx != '"' && nx != '\'') continue;
    if (is_term(ch)) t = i;
    else if (ch == ',' || ch == ';' || ch == ':') c = i;
  }
  if (t) { work.buf[t] = 0; return t; }
  if (c) { work.buf[c - 1] = '.'; work.buf[c] = 0; return c; }
  while (len && work.buf[len - 1] != ' ') len--;
  if (len) len--;
  work.buf[len] = 0;
  return len;
}
/* next lowercased word of s[0..L) from *ip: returns its 16-bit hash (0 = none),
   advances *ip past the word and leaves its start index in nw_s */
static uint8_t nw_s;
static uint16_t next_word(const char *s, uint8_t L, uint8_t *ip) {
  uint8_t i = *ip;
  while (i < L && !is_word((char)(s[i] | 32))) i++;
  if (i >= L) { *ip = i; return 0; }
  nw_s = i;
  { uint16_t h = 5381;
    while (i < L && is_word((char)(s[i] | 32))) { h = (uint16_t)((h << 5) + h + (uint8_t)(s[i] | 32)); i++; }
    *ip = i; return h; }
}
/* ?q streaming fact scorer: score every incoming sentence against the query
   keyword hashes, keep the best-scoring sentence as the anchor and the next
   sentence after it as the follower (2 connected sentences, <= 238 chars).
   Zero-drop: if nothing scores, the first real sentence (>= 15 chars) is kept. */
static uint8_t do_lookup(uint8_t flags) {
  uint8_t al = 0, to = 0, bsc = 0, st = 0; uint32_t dl;
  g_qkw_n = 0;
  { uint8_t i = 0;
    while (m_q[i] && g_qkw_n < 4) {
      uint16_t h = 5381; uint8_t j = i;
      while (m_q[j] && m_q[j] != ' ') { h = (uint16_t)((h << 5) + h + (uint8_t)m_q[j]); j++; }
      if (j > i) g_qkw[g_qkw_n++] = h;
      i = (uint8_t)j; while (m_q[i] == ' ') i++;
    } }
  uputs_P((flags & 8) ? PSTR("!mem find ") : (flags & 16) ? PSTR("?def ") : PSTR("?q ")); uputs(m_q); uputc('\n');
  dl = millis() + LOOKUP_MS;
  for (;;) {
    int16_t n = rl(ubuf, 190, dl);
    uint8_t L, sc = 0, i = 0, newa = 0; uint16_t lh;
    if (n <= 0) break;
    dl = millis() + 1200;
    L = (uint8_t)n;
    if (L < 2) continue;
    lh = hash_span(ubuf, L);
    if (flags & 2) { uint8_t s = 0; while (s < 8 && m_ans[s] != lh) s++; if (s < 8) continue; }
    { uint8_t seen = 0, k;
      while (i < L) {
        uint16_t h = next_word(ubuf, L, &i);
        if (!h) break;
        for (k = 0; k < g_qkw_n; k++) if (g_qkw[k] == h) { uint8_t b = (uint8_t)(1 << k); if (!(seen & b)) { seen |= b; sc++; } break; }   /* each keyword counts once per sentence */
      } }
    if (flags & 8) newa = (sc == g_qkw_n);                        /* host memory: all keywords must match */
    else if (sc > 0) newa = !(st & 1) || sc > bsc;
    else if (!(st & 1) && L >= 15) newa = 1;                      /* zero-drop: first real sentence */
    if (newa) {
      memcpy(work.buf, ubuf, L); work.buf[L] = 0;
      al = to = L; bsc = sc; st = 3;              /* bit0 have anchor, bit1 waiting for follower */
    } else if ((st & 2) && !(flags & 8)) {
      st &= 1;
      if (al + 5 <= FACT_MAX) {
        uint8_t avail = (uint8_t)(FACT_MAX - al - 1);
        uint8_t cp = L < avail ? L : avail;
        work.buf[al] = ' ';
        memcpy(work.buf + al + 1, ubuf, cp);
        work.buf[al + 1 + cp] = 0;
        to = (uint8_t)(al + 1 + cp);
        if (cp == L) st |= 4;                     /* follower fully stored */
      }
    }
  }
  if (!(st & 1)) return 0;
  { uint16_t h1 = hash_span(work.buf, al);
    uint16_t h2 = (st & 4) ? hash_span(work.buf + al + 1, (uint8_t)(to - al - 1)) : 0;
    uint8_t len = fact_finish(to);
    if (!len) return 0;
    if (len != to) h2 = 0;                     /* follower was cut: not fully spoken */
    m_ans[m_ans_i] = h1; m_ans[m_ans_i + 1] = h2; m_ans_i = (uint8_t)((m_ans_i + 2) & 7);
    uputs_P(L_A); uputs(work.buf); uputc('\n');
    return 1; }
}

/* ------------------------------------------------------------------ */
/* Universal action router + on-chip firewall                          */
/* ------------------------------------------------------------------ */
static const uint16_t VTAB_D[] PROGMEM = { 55159, 38909, 54752, 21083, 59971, 7876, 42842, 48391, 61571, 41543 }; /* open volume mute play pause next run type screenshot suspend */
static const uint16_t VTAB_C[] PROGMEM = { 33912, 31076, 39515, 1544, 35089, 48284, 28364, 18076, 11726 }; /* delete rm close quit kill move overwrite install lock */
static const char BLK[] PROGMEM = "rm-rf\0mkfs\0ddif\0erase\0shutdown\0reboot\0sudorm\0";
static const char UNITS[] PROGMEM = "second\0minute\0hour\0";
static uint8_t blocked(void) {
  uint8_t m = 0;
  for (uint8_t i = 0; ubuf[i] && m < 88; i++) if (ubuf[i] != ' ') scratch[m++] = ubuf[i];
  scratch[m] = 0;
  { const char *p = BLK;
    while (pgm_read_byte(p)) { if (find_subP(scratch, p) >= 0) return 1; while (pgm_read_byte(p)) p++; p++; } }
  return 0;
}
static uint8_t try_run(void) {
  uint8_t n = 0, cf = 0, m = 0;
  if (!in_tab(VTAB_C, 9, g_fw) && !in_tab(VTAB_D, 10, g_fw)) return 0;
  while (ubuf[n]) n++;
  if (blocked()) { direct_answer_P(L_CANT); return 1; }
  for (uint8_t i = 0; i < n && m < 80; ) {
    char c = ubuf[i];
    if (is_word(c)) {
      uint16_t wh = 5381;
      while (i < n && is_word(ubuf[i]) && m < 80) { c = ubuf[i]; scratch[m++] = c; wh = (uint16_t)((wh << 5) + wh + (uint8_t)c); i++; }
      if (in_tab(VTAB_C, 9, wh)) cf = 1;
    } else {
      if ((c == '.' || c == '-' || c == '_' || c == '/' || c == '=') && m < 80) scratch[m++] = c;
      else if (c == ' ' && m && scratch[m - 1] != ' ' && scratch[m - 1] != '-' && scratch[m - 1] != '/') scratch[m++] = ' ';
      i++;
    }
  }
  scratch[m] = 0;
  if (cf) { conf_id = 1; direct_answer_P(PSTR("are you sure?")); return 1; }
  direct_answer_P(pc_run() ? L_DID : L_CANT);
  return 1;
}

/* ------------------------------------------------------------------ */
/* Prompt builders                                                     */
/* ------------------------------------------------------------------ */
static void pfeed(uint16_t id) { if (ppos < MAX_PROMPT) { forward_step(ppos, id); ppos++; } }
static void feed_qtok(void) { for (uint8_t i = 0; i < qn && ppos < MAX_PROMPT - 2; i++) pfeed(qtok[i]); }
static void prompt_plain(void) {
  ppos = 0;
  pfeed(VOCAB_Q_ID); pfeed(6); feed_qtok(); pfeed(VOCAB_A_ID); pfeed(6);
}

/* ------------------------------------------------------------------ */
/* Deterministic answer flows                                          */
/* ------------------------------------------------------------------ */
static void host_head(void) {
  uputs_P(PSTR("a: cpu is ")); uput_num(host_cpu); uputs_P(L_PCT); uputs_P(PSTR("ram is ")); uput_num(host_ram); uputs_P(L_PCT);
}
static void temp_volt(int16_t t) {
  uint16_t c = sense_mv() / 10; char b[3];
  uputs_P(L_TEMP);
  if (t < 0) { uputc('-'); t = (int16_t)-t; }
  uput_num((uint16_t)t);
  uputs_P(L_DEGC);
  uput_num(c / 100); uputc('.');
  b[0] = (char)('0' + (c / 10) % 10); b[1] = (char)('0' + c % 10); b[2] = 0; uputs(b); uputc('.');
}
static void do_telemetry(void) {
  if (!pc_get_sys()) { direct_answer_P(PSTR("no data.")); return; }
  host_head();
  if (host_bat < 0) uputs_P(PSTR("no battery. ")); else { uputs_P(L_BAT); uput_num((uint8_t)host_bat); uputs_P(L_PCT); }
  uputs_P(PSTR("network ")); uputs_P(host_net ? PSTR("up.\n") : PSTR("down.\n"));
}
static void do_selfsense(void) {
  uputs_P(L_A); temp_volt(sense_temp());
  uputs_P(PSTR(" free memory is ")); uput_num(free_ram()); uputs_P(PSTR(" bytes. uptime is ")); uput_num((uint16_t)ticks()); uputs_P(PSTR(" seconds.\n"));
}
static void do_briefing(void) {
  uint8_t cnt = 0;
  pc_get_sys();
  host_head();
  temp_volt(sense_temp());
  for (uint8_t i = 0; i < TIMER_N; i++) if (timers[i].active) cnt++;
  uputc(' ');
  if (!cnt) uputs_P(PSTR("no ")); else { uput_num(cnt); uputc(' '); }
  uputs_P(PSTR("timers.\n"));
}
static const uint16_t KWH[] PROGMEM = { 24983, 58637, 61756, 39754, 7412, 61087, 36808, 61247 }; /* animal food person place computer science water thing */
static void do_clipboard(void) {
  uint8_t nk = 0, m = 0;
  uputs_P(PSTR("!clip\n"));
  { uint32_t dl = millis() + 2500;
    for (;;) {
      int16_t n = rl(ubuf, 190, dl);
      if (n <= 0) break;
      dl = millis() + 1200;
      { uint8_t L = (uint8_t)n, i = 0;
        while (i < L && nk < 3) {
          uint16_t h = next_word(ubuf, L, &i);
          if (!h) break;
          if (in_tab(KWH, 8, h)) {
            if (m) scratch[m++] = ' ';
            for (uint8_t k = nw_s; k < i && m < 86; k++) scratch[m++] = (char)(ubuf[k] | 32);
            nk++;
          }
        } } } }
  if (!nk) { direct_answer_P(L_CLIP); return; }
  while (nk < 3) { if (m) scratch[m++] = ' '; memcpy(scratch + m, "thing", 5); m += 5; nk++; }
  scratch[m] = 0;
  uputs_P(L_A); uputs_P(PSTR("this is about ")); uputs(scratch); uputc('.'); uputs_P(L_NL);
}

/* ------------------------------------------------------------------ */
/* Venting / reflective mode: "i am <oov>" / "i feel <oov>" echoes the  */
/* feeling word; g_vibe (1 byte) records the low-mood turn.            */
/* ------------------------------------------------------------------ */
static uint8_t __attribute__((noinline)) try_vent(void) {
  if (dyn_n != 1 || (qtok[2] != VW_AM && qtok[2] != VW_FEEL) || qtok[3] != VOCAB_DYN0_ID) return 0;
  g_vibe = 1;
  uputs_P(L_A); uputs_P(PSTR("you feel ")); uputs(dyn[0]);
  uputs_P(PSTR(". that sounds hard. tell me more?\n"));
  return 1;
}

/* ------------------------------------------------------------------ */
/* Memory capture, actions, confirmation, timers                       */
/* ------------------------------------------------------------------ */
static uint8_t capture_fact(void) {
  uint16_t HI = 46606, HIS = 30785, HL = 5450, HV = 12347;
  char *s = ubuf; uint8_t n = 0, p, m0 = 0;
  if (swP(s, PSTR("i like "), 7) || swP(s, PSTR("i love "), 7)) p = 0;
  else if (swP(s, W_MY, 3)) p = 3;
  else if (swP(s, PSTR("remember "), 9)) { p = 9; if (swP(s + 9, PSTR("that "), 5)) p = 14; }
  else return 0;
  while (s[n]) n++;
  while (n && (s[n - 1] == '?' || s[n - 1] == ' ' || s[n - 1] == '.')) s[--n] = 0;
  if (!p) {
    if (!s[7] || (n == 10 && !memcmp_P(s + 7, PSTR("you"), 3))) return 0;
    graph_store(HI, s[2] == 'l' && s[3] == 'i' ? HL : HV, hash_span(s + 7, (uint8_t)(n - 7)), s + 7, (uint8_t)(n - 7));
  } else {
    int8_t f = find_subP(s + p, L_IS); uint8_t q, o;
    if (f <= 0) return 0;
    q = (uint8_t)(p + f);
    if (!s[q + 4]) return 0;
    o = (uint8_t)(q + 4);
    { uint16_t ho = hash_span(s + o, (uint8_t)(n - o));
      if (p == 3 || swP(s + p, W_MY, 3)) {
        uint8_t r0 = (uint8_t)(p == 3 ? 3 : p + 3);
        graph_store(HI, hash_span(s + r0, (uint8_t)(q - r0)), ho, s + o, (uint8_t)(n - o));
      } else {
        uint16_t hs = hash_span(s + p, (uint8_t)(q - p));
        graph_store(hs, HIS, ho, s + o, (uint8_t)(n - o));
        if (swP(s + o, W_MY, 3))
          graph_store(HI, hash_span(s + o + 3, (uint8_t)(n - o - 3)), hs, s + p, (uint8_t)(q - p));
      } }
    m0 = p >= 9 ? p : 0;                    /* strip "remember [that] " for the host memory line */
  }
  /* mirror the memory line to the host's unlimited memory.tsv and read the "ok" reply */
  uputs_P(PSTR("!mem save ")); uputs(s + m0); uputc('.'); uputc('\n');
  rl(ubuf, 8, millis() + 700);
  return 1;
}
static void handle_confirm(uint8_t yes) {
  conf_id = 0;
  if (!yes) { direct_answer_P(PSTR("cancelled.")); return; }
  direct_answer_P(pc_run() ? L_DID : L_CANT);
}
static uint8_t try_timer(void) {
  uint8_t i = 0, nd = 0, u, ml = 0; uint16_t val = 0; char b[13];
  if (!has_tok(VW_REMIND) && !has_tok(VW_TIMER)) return 0;
  while (ubuf[i] && (ubuf[i] < '0' || ubuf[i] > '9')) i++;
  val = rdnum(&i, &nd);
  while (ubuf[i] == ' ') i++;
  u = ubuf[i];
  if (!val || nd > 3 || (u != 's' && u != 'm' && u != 'h')) return 0;
  { int8_t to = find_subP(ubuf, PSTR(" to "));
    if (to >= 0) { uint8_t st = (uint8_t)(to + 4), en; int8_t in;
      en = (uint8_t)strlen(ubuf);
      in = find_subP(ubuf + st, PSTR(" in ")); if (in >= 0) en = (uint8_t)(st + in);
      while (en > st && (ubuf[en - 1] == ' ' || ubuf[en - 1] == '?' || ubuf[en - 1] == '.')) en--;
      ml = (uint8_t)(en - st); if (ml > 11) ml = 11; memcpy(b, ubuf + st, ml);
    } else { memcpy_P(b, PSTR("timer"), 5); ml = 5; } }
  b[ml] = 0;
  { uint32_t sec = u == 's' ? val : u == 'm' ? (uint32_t)val * 60 : (uint32_t)val * 3600; if (sec > 65535UL) sec = 65535UL;
    if (!timer_add((uint16_t)sec, b, ml)) { direct_answer_P(PSTR("no free timer.")); return 1; } }
  { uint8_t k = (uint8_t)(u == 's' ? 0 : u == 'm' ? 1 : 2); const char *p = UNITS;
    while (k--) { while (pgm_read_byte(p)) p++; p++; }
    uputs_P(PSTR("a: timer set for ")); uput_num(val); uputc(' '); uputs_P(p); if (val != 1) uputc('s'); uputc('.'); uputs_P(L_NL); }
  return 1;
}

/* ------------------------------------------------------------------ */
/* Intent routing + main question handler                              */
/*  1 confirmation/safety state   2 math + comparisons                 */
/*  3 timers/self-sense/telemetry/clipboard/briefing                   */
/*  4 EEPROM graph store/recall   5 action router + firewall           */
/*  6 trained chat anchors (no ?, no dyn, margin >= 600)               */
/*  7 universal ?q catch-all; neural model only if ?q is unavailable   */
/* ------------------------------------------------------------------ */
static uint8_t act_lead(void) {          /* leading word is an action verb -> step 5 */
  uint16_t h = 5381; uint8_t e = 0;
  while (ubuf[e] && ubuf[e] != ' ') { h = (uint16_t)((h << 5) + h + (uint8_t)ubuf[e]); e++; }
  g_fw = h;
  return in_tab(VTAB_C, 9, h) || in_tab(VTAB_D, 10, h);
}
/* Normalized prompt hash: 16-bit djb2 over the mapped token ids after the
   style token.  MODEL_ANCHOR_HASHES / MODEL_ANCHOR_EXC are generated from
   dataset_v5.txt by gen_vocab.py (conversational, identity, joke and empathy
   rows), so future dataset rows need no manual C++ edits. */
static uint16_t qtok_hash(void) {
  uint16_t h = 5381;
  for (uint8_t i = 1; i < qn; i++) {
    h = (uint16_t)((h << 5) + h + (qtok[i] & 0xFF));
    h = (uint16_t)((h << 5) + h + ((qtok[i] >> 8) & 0xFF));
  }
  return h;
}
static void model_answer(uint8_t pre) {          /* generate + speak; shared by all model routes */
  uint8_t g = generate(pre);
  if (ans_open) { ans_flush(); return; }
  if (g & GF_CLARIFY) clarify_answer(); else direct_answer_P(PSTR("unsure."));
}
static void handle_question(uint8_t style) {
  map_question(style);
  if (conf_id) { handle_confirm(has_tok(VW_YES) || (ubuf[0] == 'y' && (!ubuf[1] || ubuf[1] == '?'))); return; }
  if (try_cmp()) return;
  if (try_math()) return;
  if (!act_lead()) {
    if (try_timer()) return;
    if (has_tok(VW_TEMPERATURE) || has_tok(VW_UPTIME) || has_tok(VW_CHIP) || (has_tok(VW_FREE) && (has_tok(VW_MEMORY) || has_tok(VW_RAM)))) { do_selfsense(); return; }
    { uint8_t st = has_tok(VW_STATUS), pc = find_subP(ubuf, PSTR("pc")) >= 0 || has_tok(VW_COMPUTER);
      if ((st && (has_tok(VW_SYSTEM) || pc)) || (pc && qtok[1] == VW_HOW && qtok[2] == VW_IS) ||
          has_tok(VW_BATTERY) || has_tok(VW_CPU) || has_tok(VW_RAM) ||
          ((has_tok(VW_NETWORK) || has_tok(VW_WIFI)) && (st || has_tok(VW_UP) || has_tok(VW_DOWN)))) { do_telemetry(); return; }
      if (has_tok(VW_CLIPBOARD) || (qtok[1] == VW_WHAT && (has_tok(VW_THIS) || has_tok(VW_ERROR)))) { do_clipboard(); return; }
      if (find_subP(ubuf, PSTR("brief")) >= 0 || (has_tok(VW_REPORT) && (st || qn <= 3))) { do_briefing(); return; }
    }
  }
  if (capture_fact()) { direct_answer_P(PSTR("remembered.")); return; }
  if (graph_recall()) {
    const char *sp = ubuf + rec_st;
    uputs_P(L_A);
    if (rec_lab == 3) uputs_P(PSTR("your name is "));
    else if (rec_lab == 2) { uputs_P(PSTR("you ")); for (uint8_t k = 0; k < rec_sl; k++) uputc(sp[k]); uputc(' '); }
    else { uputs_P(rec_lab == 1 ? PSTR("your ") : PSTR(""));
      for (uint8_t k = 0; k < rec_sl; k++) uputc(sp[k]); uputs_P(L_IS); }
    uputs(ctx_val);
    if (rec_obj2[0]) { uputs_P(L_DOT); uputs(ctx_val); uputs_P(L_IS); uputs(rec_obj2); }
    uputc('.'); uputs_P(L_NL); return;
  }
  { uint16_t a = qtok[1], b = qtok[2], c = qtok[3];
    if ((((a == VW_WHAT || a == VW_WHO) && (b == VW_IS || b == VW_WAS) && c == VW_MY) ||
         (((a == VW_WHAT && (b == VW_DO || b == VW_DID)) || (a == VW_WHO && b == VW_AM)) && c == VW_I) ||
         (a == VW_DO && b == VW_YOU && c == VW_REMEMBER))) {
      if (build_query() && do_lookup(8)) return;
      direct_answer_P(PSTR("i do not remember.")); return; }
    if ((a == VW_WHO || a == VW_WHAT) && b == VW_IS && c >= VOCAB_DYN0_ID && c < VOCAB_DYN0_ID + DYN_MAX) {
      if (build_query() && do_lookup(8)) return; } }
  if (try_run()) return;
  { uint8_t qmark = has_tok(3), qw = in_tab(QTAB, NQTAB, qtok[1]), fk = follow_kind(), tried = 0;
    uint16_t qh = qtok_hash();
    if (g_fresh && qh == 61690) {             /* "how are you feeling?" right after flashing */
      g_fresh = 0; ee_write(1023, (uint8_t)(BUILD_ID ^ 0x80)); uputs_P(L_A); uputs_P(PSTR("i feel better than ever. ")); temp_volt(sense_temp()); uputs_P(L_NL); return;
    }
    if (fk == 1) { if (do_lookup(6)) return; direct_answer_P(L_IDK); return; }
    if (fk == 2 || fk == 3) {
      if (follow_query(fk)) {
        tried = 1;
        if (do_lookup(0)) return;
        if (fk == 2 && scratch[0]) {            /* merged query empty: retry the fresh query alone */
          uint8_t i = 0; while ((m_q[i] = scratch[i]) != 0) i++;
          if (do_lookup(0)) return;
        }
      }
    }
    /* 6. plain-chat anchor: no '?', no dynamic slot, trained and confident (margin >= 600)
          or on the generated low-margin whitelist (MODEL_ANCHOR_EXC) */
    if (!tried && !qmark && !qw && !dyn_n) {
      prompt_plain();
      g_ftok = predict_next();
      if (g_margin >= ANCHOR_MARGIN || in_tab(MODEL_ANCHOR_EXC, MODEL_ANCHOR_EXC_COUNT, qh)) { model_answer(1); return; }
    }
    /* 6b. generated conversational/identity/joke/empathy whitelist (dataset_v5.txt):
           answers as itself even with '?' / question-word prefix, before any ?q lookup */
    if (!tried && !dyn_n && in_tab(MODEL_ANCHOR_HASHES, MODEL_ANCHOR_COUNT, qh)) { prompt_plain(); model_answer(0); return; }
    if (!tried && try_vent()) return;
    if (!tried && build_query()) {
      tried = 1;
      if (do_lookup(0)) return;
      if (dyn_n && qw && g_qcnt == 1) { if (!do_lookup(16)) direct_answer_P(L_IDK); return; }
    }
    if (!tried && qmark && qn <= 4 && qtok[1] >= VW_WHAT && qtok[1] <= VW_HOW) { clarify_answer(); return; }
    prompt_plain(); model_answer(0); }
}

/* ------------------------------------------------------------------ */
/* Line intake + main                                                  */
/* ------------------------------------------------------------------ */
static void process_raw_question(char *raw) { uint8_t style = VOCAB_CASUAL_ID; norm_q(raw, &style); handle_question(style); last_act = millis(); idle_done = 0; }
static void ping_done(void) { uputs_P(PSTR("PONG\n")); if (boot_brief) { boot_brief = 0; do_briefing(); } }
int main(void) {
  uart_init(); clock_init(); ADCSRA = _BV(ADEN) | _BV(ADPS2) | _BV(ADPS1) | _BV(ADPS0); timer_load();
  if (ee_read(1023) != (uint8_t)(BUILD_ID ^ 0x80)) { ee_write(1023, BUILD_ID); g_fresh = 1; }   /* pending fresh-flash state */
  last_act = millis(); boot_brief = 1; host_bat = -1;
  for (;;) {
    if (UCSR0A & _BV(RXC0)) {
      int c = UDR0;
      last_act = millis(); idle_done = 0; warn_flags = 0;
      if (c == 'P') { if (rl(ubuf, 8, millis() + 800) == 3 && !memcmp_P(ubuf, PSTR("ING"), 3)) ping_done(); }
      else if (c == 'Q') {
        uint32_t dl = millis() + 800;
        while (!(UCSR0A & _BV(RXC0))) { if (past(dl)) break; }
        if (!(UCSR0A & _BV(RXC0)) || UDR0 != ':') continue;
        { int16_t n = rl(ubuf + 96, 94, millis() + 1500); if (n >= 0) { ubuf[96 + n] = 0; process_raw_question(ubuf + 96); } }
      } else { rl(ubuf, 40, millis() + 800); }
    }
    timer_tick();
    if (!idle_done && (millis() - last_act) >= IDLE_MS) {
      idle_done = 1;
      if (!warn_flags && pc_get_sys()) {
        int16_t t = sense_temp();
        if ((host_bat >= 0 && host_bat < 15) || t >= 60) {
          warn_flags = 1; uputs_P(L_A); uputs_P(W_WARN);
          if (t >= 60) { temp_volt(t); uputs_P(PSTR(".\n")); }
          else { uputs_P(L_BAT); uput_num((uint8_t)host_bat); uputs_P(L_PCT); uputs_P(L_NL); }
        }
      }
      last_act = millis();
    }
  }
  return 0;
}

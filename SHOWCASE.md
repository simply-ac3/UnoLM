# UnoLM v5.0 — Keynote Showcase Script

A verified, ordered "one more thing" demo chain. Every line below was
rehearsed live on the Uno R3 (`/dev/cu.usbmodem31301`) through `unolm`.

**Automated version:** run `unolm -showcase` — it launches the bridge, prints
what is being tested before every question, runs the whole chain below, checks
each answer (PASS/FAIL) and restores your clipboard when done.

## Before you walk on stage (2 minutes)

1. Plug in the Uno R3 (v5.0 firmware already flashed), make sure Wi-Fi works.
2. In Terminal:
   ```bash
   printf "computer science notes for the demo" | pbcopy   # for the clipboard act
   unolm
   ```
3. Wait for the boot line (`uno> cpu is … temperature is … voltage is … no timers.`).
4. Optional: `clear` won't work inside the bridge; just keep the window tall.

Timing to expect: deterministic answers 0.0–0.2 s, `?q` web/weather/clock
0.3–1.5 s, model chat 2.5–4.5 s. Pause after each `you>` line.

**How the identity trade-off is fixed:** `gen_vocab.py` now builds
`MODEL_ANCHOR_HASHES` (16-bit hashes of every non-factual conversational /
identity / joke / empathy prompt in `dataset_v5.txt`) and `MODEL_ANCHOR_EXC`
(the low-margin plain anchors) into `vocab.h`. Right before the `?q` fallback
the Uno checks `dyn_n == 0` and the normalized prompt hash: a match goes
straight to the 49,920-parameter model, so UnoLM answers as itself and tells
its own jokes even while the bridge is connected. Factual `?` questions are
not in the whitelist and still go to `?q`.

---

## Act 1 — It wakes up (personality) · ~25 s

| Type | Uno says |
| :--- | :--- |
| *(on launch, automatic)* | `cpu is 11 percent. ram is 51 percent. temperature is 36 degrees celsius. voltage is 4.00. no timers.` |
| `hello` | `hello.` |
| `who are you?` | `i am uno, a tiny bot on an arduino uno board.` |
| `what is your name?` | `my name is uno llm.` *(tethered identity — generated `MODEL_ANCHOR_HASHES`)* |
| `nice to meet you` | `nice to meet you too.` *(low-margin anchor — generated `MODEL_ANCHOR_EXC`)* |
| `how are you?` | `i am fine. thanks.` |
| `tell me a joke?` | `why did the robot sleep? it was tired.` *(tethered joke — generated `MODEL_ANCHOR_HASHES`)* |
| `i am sad` | `i am sorry you are sad. i am here for you.` |
| `i am stressed` | `you feel stressed. that sounds hard. tell me more?` *(deterministic venting/reflective mode + 1-byte vibe state; anchored `i am sad` still uses the trained empathy reply)* |
| `status report` | `cpu is 12 percent. ram is 51 percent. temperature is 36 degrees celsius. voltage is 4.00. no timers.` |

*(Numbers are live host/chip values; wording is exact.)*

## Act 2 — Instant math + comparisons, 100% on-chip · ~10 s

| Type | Uno says |
| :--- | :--- |
| `what is 12 times 12?` | `the answer is 144.` |
| `what is 10 divided by 4?` | `the answer is 2.5.` |
| `what is 2 power 8?` | `the answer is 256.` |
| `is 5 bigger than 3?` | `yes. 5 is bigger than 3.` |
| `is 50 bigger than 100?` | `no. 50 is smaller than 100.` |
| `is 7 bigger than 2?` | `yes. 7 is bigger than 2.` |
| `is 5 bigger than 5?` | `no.` |

## Act 3 — It remembers you (EEPROM, survives unplugging) · ~20 s

| Type | Uno says |
| :--- | :--- |
| `my favorite color is blue` | `remembered.` |
| `what is my favorite color?` | `your favorite color is blue.` |
| `i like pizza` | `remembered.` |
| `what do i like?` | `you like pizza.` |
| `my sister is lisa` | `remembered.` |
| `remember lisa is a doctor` | `remembered.` |
| `who is my sister?` | `your sister is lisa. lisa is a doctor.` |
| `remember tom is my brother` | `remembered.` |
| `who is my brother?` | `your brother is tom. tom is my brother.` |
| `my name is bob` | `remembered.` |
| `who am i?` | `your name is bob.` |
| `what is my favorite drink?` | `i do not remember.` *(no EEPROM triple and no `memory.tsv` line matches both keywords)* |

Every capture above is also mirrored as a raw canonical line to the host's
`memory.tsv` (`!mem save <line>.` → `ok`, exact-line dedup). If the 30-slot
EEPROM graph evicts a fact, the same question falls back to `!mem find` and
the Uno's own all-keyword scorer answers from the host file — unlimited host
memory, zero parsing in Python.

## Act 4 — It does things — safely (router + firewall) · ~15 s

| Type | Uno says |
| :--- | :--- |
| `open calculator` | `okay. done.` *(Calculator opens)* |
| `screenshot` | `okay. done.` *(saved to Desktop)* |
| `run uptime` | `okay. done.` |
| `run rm -rf /` | `cannot do that.` ← **the firewall moment** |
| `delete notes.txt` | `are you sure?` |
| `no` | `cancelled.` |
| `lock the screen` | `are you sure?` |
| `no` | `cancelled.` |

## Act 5 — It answers anything: the query is built on-chip · ~25 s (needs internet)

| Type | Uno says |
| :--- | :--- |
| `what is on my clipboard?` | `this is about computer science thing.` |
| `what is the capital of germany?` | `The capital of Germany is the city of Berlin. It is the seat of the Federal President of Germany, whose official residence is Bellevue Castle.` *(2 sentences: anchor + follower)* |
| `who is albert einstein?` | `Albert Einstein was a German-born theoretical physicist best known for developing the theory of relativity. Einstein also made important contributions to quantum theory.` |
| `what is the weather in tokyo?` | `Current weather in tokyo is 57F and clear sky with 5 mph wind. Today's high in tokyo is 58F and the low is 34F.` *(live Open-Meteo values)* |
| `what time is it?` | `time is 20:35. date is 2026-12-31.` *(live clock + date)* |
| `what is zyzzyva?` | `Zyzzyva is a genus of South American weevils, often found on or near palm trees. It was first described in 1922 by Thomas Lincoln Casey Jr., based on specimens obtained in Brazil by Herbert Huntingdon Smith.` |
| `what is florbnic?` | `i do not know.` *(single-token gate: no title/heading match → zero lines → `?def` also empty → honest on-chip miss)* |
| `what is quixotic?` | `Possessing or acting with the desire to do noble and romantic deeds, without thought of realism and practicality; exceedingly idealistic. Impulsive.` *(silent `?def` fallback: `?q` returns zero lines for this single unknown word, so the Uno asks the raw dictionary pipe and scores/clean-cuts the definition on-chip)* |
| `what is the capital of germany?` | `The capital of Germany is the city of Berlin. It is the seat of the Federal President of Germany, whose official residence is Bellevue Castle.` |
| `what about japan?` | `The capital of Japan is Tokyo. Throughout its history, Japan has had capitals at locations other than Tokyo.` *(the Uno merges the previous head word and asks `?q capital japan`)* |
| `what is the eiffel tower?` | `The Eiffel Tower is a lattice tower on the Champ de Mars in Paris, France. It is named after the engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889.` |
| `tell me more` | `The Eiffel Tower is the most visited monument with an entrance fee in the world: 6.91 million people ascended it in 2015. It was designated a monument historique in 1964, and was named part of a UNESCO World Heritage Site in 1991.` *(skips the spoken sentences on-chip)* |
| `another one` | `The tower received 5,889,000 visitors in 2022. The tower is 330 metres tall, about the same height as an 81-storey building, and the tallest structure in Paris.` *(brainstorming follow-up: re-queries the topic and skips every spoken sentence pair)* |

Presenter line: *"The Arduino built the query itself — it stripped the stop
words, remembered the topic, sent `?q`, scored every sentence that came back
by keyword hashes, kept the best sentence plus the next one, cut cleanly at
238 bytes, and chose the answer. The Mac only fetched raw text — and for a
single unknown word it refuses to guess: no Wikipedia title or Instant Answer
heading match, no answer. The Arduino says 'i do not know.'"*

## Act 6 — The grand finale: it interrupts you (proactive timer) · ~20 s

| Type | Uno says |
| :--- | :--- |
| `remind me in 12 seconds to stretch` | `timer set for 12 seconds.` |
| `what is your favorite color?` | `i like blue.` *(tethered identity anchor)* |
| `tell me a joke?` | `why did the robot sleep? it was tired.` *(tethered via `MODEL_ANCHOR_HASHES`)* |
| `thanks` | `you are welcome.` |
| *(unprompted, within 12 s)* | `reminder: stretch.` |
| `goodbye` | `goodbye. have a good day.` |
| `exit` | *(leaves the bridge)* |

If the reminder lands while you are waiting on another answer, pause a beat —
the interactive bridge prints every `uno>` line as it arrives.

---

## Optional drop-in lines (all verified live)

- `what is photosynthesis?` → `Photosynthesis is a system of biological processes by which photopigment-bearing autotrophic organisms, such as most plants, algae and cyanobacteria.` *(long sentence clause-cut cleanly at the comma)*
- `what is a black hole?` → `A black hole is an astronomical body so compact that its gravity prevents anything, including light, from escaping.`
- `who is nikola tesla?` → `Nikola Tesla was a Serbian-American engineer, futurist, and inventor. He is known for his contributions to the design of the modern alternating current electricity supply system.`
- `who is the president of france?` → `The president of France, officially the president of the French Republic or president of the Republic, is the executive head of state of France, and the commander-in-chief of the French Armed Forces.`
- `are you a robot?` → `i am a tiny bot on an arduino.` *(tethered identity anchor)*
- `who made you?` → `a human made me with code.` *(tethered identity anchor)*
- `can you help me?` → `yes. tell me what you need and i will try.` *(tethered smalltalk anchor)*
- `what is your favorite food?` → `i like simple food…` *(model answer; greedy decoding, deterministic)*
- `how are you feeling?` right after flashing (first ask only, `EEPROM[1023]` build ID pending) → `i feel better than ever. temperature is 36 degrees celsius. voltage is 3.97.`; later asks → `i feel good. i am happy to chat with you.`
- `i feel lonely?` → `you feel lonely. that sounds hard. tell me more?` *(deterministic venting/reflective mode)*
- `what is my favorite food?` after EEPROM eviction → `my favorite food is sushi.` *(host `memory.tsv` via `!mem find`, all keywords must match)*
- `what is the weather?` (no city) → `Current weather in chicago is 35F and overcast with 7 mph wind. Today's high in chicago is 42F and the low is 28F.` *(IP geolocation; city varies)*
- `what date is it?` → `date is 2026-12-31. day is thursday.`
- `what is a robot?` → `A robot is a machine, especially one programmable via a computer, capable of automatically carrying out a complex series of actions. A robot can be guided by an external or internal control device.` *(factual `?` → `?q`, not the model anchor)*
- `what is chatgpt?` → `ChatGPT is a generative artificial intelligence chatbot developed by OpenAI. Released on November 30, 2022, it uses large language models   specifically, generative pre-trained transformers   to generate text in response to user prompts.`
- `what is machine learning?` → `Machine learning is a process in the field of artificial intelligence where a computer system uses statistical algorithms, often neural networks, to encode underlying patterns from data and becomes able to generalize to unseen data.`

## Closing slide numbers

- **49,920** parameters · 3-bit linear weights · 1-bit sign embeddings
- **32,214 B** Flash (42 B free) · **1,797 B** SRAM (251 B free) on an ATmega328P @ 16 MHz
- **17** on-chip subsystems · **399-row** runtime prompt set at 99.5% PyTorch / 99.25% integer-simulator exact
- **178** generated `MODEL_ANCHOR_HASHES` + **3** `MODEL_ANCHOR_EXC` (from `dataset_v5.txt` + shipped weights)
- **129/129** offline behavioral checks · **77/77** bridge unit checks · **136/136** real-Uno checks · **57/57** showcase checks
- The PC bridge is a raw I/O pipe: `?q`, `?def`, `!mem save/find`, `!sys`, `!clip`, `!act run` — no NLP, no scoring, no text generation

## Rehearsal tips

- Demo twice? The EEPROM facts persist; the same commands simply re-save them
  (and `what is my favorite drink?` stays an honest miss; every capture is
  also appended raw to `memory.tsv`, deduped).
- Fresh-flash greeting: `how are you feeling?` answers `i feel better than
  ever.` + live chip temperature only on the first ask after flashing
  (`EEPROM[1023]` build ID). Clear EEPROM or re-flash to see it again; later
  asks use the trained anchor `i feel good. i am happy to chat with you.`
- Venting lines: `i am stressed`, `i feel lonely?` and other `i am/feel <oov>`
  forms echo the feeling word deterministically; anchored empathy rows
  (`i am sad`) still use the model reply. `?def` only fires for a single
  unknown word whose `?q` lookup returned nothing (e.g. `what is quixotic?`).
- Live web lines can vary by provider; the stable Act 5 answers across
  rehearsals are `capital of germany`, `albert einstein`, `zyzzyva`,
  `florbnic` → `i do not know.`, `quixotic` → dictionary definition,
  `time`/`date`, `weather in tokyo` (numbers vary), `what about japan?`,
  `eiffel tower`, `tell me more` and `another one`.
- Future chat/identity rows: add them to `dataset_v5.txt`, run
  `.venv/bin/python gen_vocab.py` (regenerates `MODEL_ANCHOR_HASHES`,
  `MODEL_ANCHOR_EXC` and `STOPB` in `vocab.h`) and re-flash with
  `./build_firmware.sh /dev/cu.usbmodem31301` — no manual C++ hash edits.
- To re-flash before the show: `./build_firmware.sh /dev/cu.usbmodem31301`.
- Want a clean slate? Power-cycle the Uno (facts and timers persist in EEPROM).

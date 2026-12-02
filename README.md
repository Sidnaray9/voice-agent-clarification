# Voice Agent That Knows When to Ask: Confidence-Aware Clarification Before Tool Calls

I built a spoken restaurant-booking agent (Whisper ASR, a rule-based dialogue manager, a local LLM calling tools, TTS). Before it searches or books anything, it decides whether to ask the user a follow-up question, confirm a value explicitly, or confirm it implicitly. It chooses the right move on 11 of 12 hand-written test utterances.

![Whisper size vs WER](assets/whisper_wer.png)

## Why I built this
A voice agent fails quietly. When ASR mishears "photosynthesis", the retriever fetches the wrong passages and the LLM answers the wrong question with full confidence. My speech experiments showed that WER alone does not predict these failures: one transcript with a 28.57% WER left retrieval untouched, while losing a single content word wiped it out. What matters is *which* word is wrong. So I wanted an agent that notices when a key value is uncertain and asks, instead of acting on a guess. I built this during my MSc in AI.

## What I did
- **Measured the speech front end.** I benchmarked Whisper tiny, base, small and medium on 40 FLEURS English utterances with a substitution, deletion and insertion breakdown. I also recorded myself under four conditions (quiet, named entity, fast speech, background noise) and traced each ASR error through TF-IDF retrieval over 50,000 Wikipedia passages and RAG answers.
- **Built a dialogue manager that runs before the LLM.** It extracts the area, food and price slots with a status (missing, exact, whole-word, fuzzy, unknown) and a confidence score. A policy then maps confidence bands to a move:
  - an unsupported or low-confidence value gets an explicit confirmation;
  - a medium-confidence value gets an implicit confirmation ("OK, chinese food. In what area?");
  - an empty slot gets a follow-up question;
  - only a fully confirmed request reaches the LLM.
- **Kept the state safe.** Uncertain values are held as *pending* and are only written to the dialogue state once the user's next turn accepts them: "yes", or answering the follow-up without objecting. A "no" or a different value discards them. The LLM never sets search constraints itself; the agent overrides its tool arguments with the confirmed state.
- **Removed a rule that was fitted to the tests.** An earlier version lowered confidence whenever "restaurant" was misspelled, which existed only to pass one test case. I replaced it with plain confidence bands and reran the evaluation (below).
- **Wired in ASR word confidence.** `asr.transcribe` returns Whisper's per-word probabilities. The dialogue manager caps a slot's confidence at the probability of the words it came from, so an acoustically uncertain "chinese" is confirmed rather than searched.

## Results
**Whisper size vs WER** (40 FLEURS English test utterances, 864 reference words, greedy decoding, single run)

| Model | WER | Substitutions | Deletions | Insertions |
|---|---|---|---|---|
| tiny | 14.47% | 81 | 9 | 35 |
| base | 10.76% | 68 | 7 | 18 |
| small | 6.13% | 40 | 4 | 9 |
| medium | 4.17% | 30 | 3 | 3 |

**How ASR errors reach retrieval** (my own recordings with Whisper medium, one recording per condition)

| Condition | What Whisper heard | WER | Top-3 retrieval overlap with the intended question | Answer similarity |
|---|---|---|---|---|
| Quiet | "What is the capital of France?" | 0.00% | 1.000 | 1.000 |
| Named entity | "Develop the theory of general relativity." | 28.57% | 1.000 | 1.000 |
| Fast speech | "What is what is in this?" (photosynthesis) | 133.33% | 0.000 | 0.101 |
| Background noise | "Where is the Amazon located?" (River dropped) | 16.67% | 0.667 | 0.857 |

The mean WER over the four recordings was 44.64%. The named-entity case shows that a high WER can be harmless when the content words survive. The fast-speech case shows that one lost content word breaks retrieval completely, and the model correctly answered "I don't know".

**Clarification policy** (12 hand-written utterances: missing slots, misspellings, unsupported values, simulated noisy ASR; deterministic)

| Version | Correct move |
|---|---|
| Original, with the "restaurant" misspelling penalty | 12/12 |
| Rebuilt, plain confidence bands (this repo) | **11/12** |

The miss is "i want a restarant in the senter". The test expects an explicit confirmation because the rest of the utterance is noisy, but slot-level text confidence for "senter" is the same as in "Find me something in the senter", where implicit confirmation is expected. Text alone cannot separate the two cases; the ASR word probabilities above can, and that is the next thing I will evaluate. Twelve hand-written cases are a sanity check, not a benchmark.

Limitations: one speaker, one recording per condition, and a different sentence in each condition, so the speech experiment is exploratory. The TF-IDF retriever matches words, not meaning: "capital of France" retrieves a venture-capital firm, and the LLM still answered correctly, apparently from its own knowledge. A sentence that corrects itself ("not chinese, actually italian") is parsed as chinese.

## Tech stack
Python, OpenAI Whisper, jiwer, Ollama (Llama 3.1 8B), scikit-learn (TF-IDF retrieval), gTTS, Hugging Face Datasets, pytest. Speech experiments run on a Colab GPU; the dialogue manager runs on CPU.

## How to run
```bash
git clone https://github.com/Sidnaray9/voice-agent-clarification.git
cd voice-agent-clarification
pip install -r requirements.txt
python scripts/evaluate_clarification.py   # clarification policy evaluation, no LLM needed
pytest -q                                  # 14 tests: slot parsing, pending state, tools, agent
```

To chat with the agent, install [Ollama](https://ollama.com), run `ollama pull llama3.1:8b-instruct-q4_K_M`, then run `python scripts/chat.py`. Add `--voice` to type paths to audio files instead of text, and `--speak` to hear the replies. The Whisper benchmark and the retrieval experiment are in `notebooks/whisper_asr_benchmark.ipynb`; open it in Colab with a GPU runtime.

## Project structure
```
src/voice_agent/
  nlu.py        slot extraction with status and confidence
  policy.py     confidence bands -> follow-up / explicit / implicit / none
  state.py      dialogue state with pending (unconfirmed) values
  manager.py    runs before the LLM; confirmation and correction handling
  responses.py  wording for each move
  agent.py      dialogue manager + LLM tool loop
  tools.py      restaurant search, booking, cancellation
  llm.py        Ollama client
  asr.py        Whisper transcription with word probabilities
  rag.py        TF-IDF retriever and spoken-QA prompt
  tts.py        gTTS speech output
scripts/        evaluate_clarification.py, chat.py, build_wiki_passages.py
eval/           test utterances (scored set and stress set)
notebooks/      Whisper benchmark and ASR-to-retrieval experiment (Colab)
results/        evaluation output
```

## What I'd do next
- Evaluate the Whisper word-confidence signal on recorded requests, then grow the test set well beyond 12 utterances so the thresholds are not fitted to it.
- Replace TF-IDF with a dense retriever (a small open embedding model with FAISS) and require answers to cite a retrieved passage.
- Add a browser demo (Gradio) so the agent can be tried by voice.

## Acknowledgements
Built with [OpenAI Whisper](https://github.com/openai/whisper) (Radford et al., 2022), [jiwer](https://github.com/jitsi/jiwer), [Ollama](https://ollama.com) and Meta Llama 3.1, [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (answer generation in the original speech experiment), [gTTS](https://github.com/pndurette/gTTS), [scikit-learn](https://scikit-learn.org) and [Hugging Face Datasets](https://github.com/huggingface/datasets). Speech data: [FLEURS](https://huggingface.co/datasets/google/fleurs) (Conneau et al., 2022). The original retrieval runs used 50,000 passages from a December 2020 English Wikipedia intro dump; this repo rebuilds the same kind of passage set from [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia), so retrieved titles may differ.

## License
MIT

---
Built by Sid Narayanan · [LinkedIn](https://www.linkedin.com/in/siddharth-narayanan-19b86722a/) · [GitHub](https://github.com/Sidnaray9)

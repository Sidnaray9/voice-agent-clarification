# Data

| File | What it is | How to get it |
|---|---|---|
| `restaurants.json` | 10 synthetic restaurants (name, area, food, price range, address) used by the booking tools | Included |
| `wiki_passages.jsonl` | Wikipedia intro passages, one JSON object per line: `{"title": ..., "text": ...}` | `python scripts/build_wiki_passages.py --n 50000` streams them from the public [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) dataset (CC BY-SA 4.0) |
| FLEURS English test split | Read speech with reference transcripts, used for the Whisper benchmark | Loaded in the notebook from [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0) |

The custom recordings used in the speech-condition experiment were my own voice and are not included.

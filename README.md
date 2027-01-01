# Text generation with bidirectional LSTMs and Doc2Vec

In 2018, I trained two neural networks on the [52 chapters](data/Artistes_et_Phalanges-David_Campion) of my French novel *Artistes et Phalanges*. One wrote possible continuations, word by word. The other tried to pick the next sentence. Could a second network help the first one carry on a conversation?

[Original article](https://medium.com/@david.campion/text-generation-using-bidirectional-lstm-and-doc2vec-models-1-3-8979eb65cb3a) · [2018 notebooks and README](https://github.com/campdav/Text-Generation-using-Bidirectional-LSTM-and-Doc2Vec-models/tree/v2018) · [2027 experiments and results](REVISION.md)

## Nine years later

When I came back to the code, I found that I had mistaken cosine distance for similarity. My selector picked the vector **farthest** from the network’s prediction. I changed it to pick the closest. I also found that I was sending Doc2Vec the word generator’s rolling window. It now receives the full candidate sentence.

I retrained both networks and went back to a scene in the novel. Mara thinks she saw a shadow. Nolan turns pale. She tells him she was probably mistaken. I read the proposed replies before looking at the scores and chose this one.

> — Je ne sais pas…
>
> *I don’t know…*

The second network chose it too. Then I let the two networks write five sentences in a separate run. I read *je ne sais pas* five times in the last four.

I went back to the moment before the first repetition and drew seven fresh candidates at the same temperature (0.201). **All seven contained those four words.** At 0.34, four still did. [Section 42](REVISION.md#42-what-happens-after-the-first-reply) shows all fourteen candidates.

## Can the network recognize the line I wrote?

I paired passages from a set of 1,226 validation examples, excluding pairs that overlapped or had identical endings. Given the previous 15 sentences, could the predictor distinguish the actual next sentence from one that followed another passage?

| Predictor | All eligible pairs | Endings 16–30 sentences apart |
| --- | ---: | ---: |
| Mean of the 15 sentence vectors | **63.06%** | 55.85% |
| Bidirectional LSTM at epoch 12 | 62.73% | **58.10%** |

The mean did slightly better overall. The network gained 2.25 percentage points over the mean on nearby endings. I used that same nearby score to choose the checkpoint, and Doc2Vec had seen the whole novel. These validation scores describe one run.

In this test, the sentence I wrote was always one of the choices. In the dialogue, the selector could only choose among the lines the first network gave it.

## Working with the notebooks

I ran all three notebooks with Python 3.12 on an Apple Silicon Mac. From the repository root, create a fresh environment if needed.

```sh
python3.12 -m venv "$HOME/.venvs/revision-llm"
source "$HOME/.venvs/revision-llm/bin/activate"
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
```

With the environment active, run the [ranking](tests/test_cosine_ranking.py) and [generation](tests/test_generation.py) tests, then start JupyterLab. The 13 tests use controlled inputs and require no trained models.

```sh
python -B -m unittest discover -s tests -v
python -m jupyterlab
```

1. [Generate a sentence](<1 - generate sentence.ipynb>) trains the first bidirectional LSTM to predict the next token from the previous 30 and saves the vocabulary. On my Mac, each of the first five epochs took about 35 minutes.
2. [Select the next sentence](<2 - select next sentence.ipynb>) trains Doc2Vec and a second bidirectional LSTM to predict the next sentence vector from the preceding 15.
3. [Generate a paragraph](<3 - generate paragraph.ipynb>) loads the saved models, generates seven candidates per step in the example, and adds the selected sentence to the context.

The third notebook needs the files that the first two write to `save/`. The trained weights stay on your machine. If you have several runs, select the matching directories in the first loading cell of notebook 3.

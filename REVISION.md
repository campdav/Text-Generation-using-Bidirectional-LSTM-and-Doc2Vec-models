# Revisiting the 2018 text generator

In 2018, I tried to get two neural networks to write the next line of a conversation. One proposed sentences, one word at a time. The other tried to predict where the conversation would go next. How well did I get them to work together?

[Original notebook, April 2018](https://github.com/campdav/Text-Generation-using-Bidirectional-LSTM-and-Doc2Vec-models/blob/d5f751e4bd3aad02fb906ba7a26b355874b6c4af/3%20-%20generate%20paragraph.ipynb) · [Current notebook](<3 - generate paragraph.ipynb>) · [Regression tests](tests/test_cosine_ranking.py)

## 1. Revisiting the original code

Back in 2018, I wanted to select the sentence whose vector was closest to the one predicted by the second BiLSTM. Yet my code consistently chose the most distant candidate. How did I get that backwards?

I treated the result of `scipy.spatial.distance.cosine` as a similarity. For two nonzero vectors, the function returns the cosine distance.

$$d(u,v) = 1 - \frac{u \cdot v}{\|u\| \|v\|}$$

So the closer the vectors are in direction, the smaller the number. I had used `max` where I needed `min`.

Let's see what happens with three candidates.

```python
from scipy.spatial.distance import cosine

def compare_rankings(prediction):

    candidates = {
        "A": [1, 0],
        "B": [0, 1],
        "C": [-1, 0]
    }

    distances = {}

    for name, vector in candidates.items():
        distance = cosine(vector, prediction)
        distances[name] = distance

        print(f"{name} | similarity: {1-distance: .3f}"
              f" | distance: {distance:.3f}")

    print()
    print("2018 selection:", max(distances, key=distances.get))
    print("2027 selection:", min(distances, key=distances.get))

compare_rankings([1, 0])
```

For the reference prediction `[1, 0]`, the three candidates give the following results.

| Candidate | Vector | Cosine similarity | Cosine distance | Selected by |
| --- | --- | ---: | ---: | --- |
| A | `[1, 0]` | 1 | 0 | Minimum distance |
| B | `[0, 1]` | 0 | 1 | Neither rule |
| C | `[-1, 0]` | −1 | 2 | Maximum distance |

The original code picked C. Changing `max` to `min` picks A. When two candidates are equally close, the first one wins. This example uses nonzero vectors.

## 2. What was I actually comparing?

While following a candidate through the code, I noticed that `generate_phrase()` returns two things.

- The sentence I just generated.
- The updated sequence of tokens that the first BiLSTM uses to predict the next word.

I had used the second one to infer the Doc2Vec vector of each candidate. Take this line from the original output.

> Panicaut se tourne vers Silvi.

With a sliding window of 20 tokens, only six come from the new sentence. The other fourteen come from the preceding text. If I generate a sentence longer than 20 tokens, I lose its beginning instead.

What do I want to compare? The second BiLSTM uses the previous 15 sentences to predict the vector of the next one. It makes sense to compare its prediction with the vector of the entire sentence I just generated.

I now give Doc2Vec the generated sentence and keep the sliding window for the next word prediction.

I reconstructed the two inputs for the line about Panicaut from the original output. Punctuation counts as a token.

| Input | Tokens | Text |
| --- | ---: | --- |
| Rolling window | 20 | qui se racle la gorge . — c’ est un peu de temps ! panicaut se tourne vers silvi . |
| Generated sentence | 6 | panicaut se tourne vers silvi . |

The generator inserts a space before each token. Splitting its output recovers those tokens, including the final period. Both parts of the candidate remain available to the next iteration.

```python
candidate_tokens = candidate[0].split()
V = np.array(d2v_model.infer_vector(candidate_tokens))
```

## 3. Where did Mara’s words go?

When I printed the seed, I noticed it started with a comma.

> , s' exclame mara , confuse de la réaction de son ami . il y a probablement une erreur .

I could tell that Mara had spoken. What had she said? I ran `create_seed()` again on the same passage, this time asking for 30 tokens instead of 20. These are the ten tokens I got back at the beginning.

> lui noue la poitrine . - ne sois pas inquiet

Mara was trying to reassure Nolan. “Don’t worry.”

I had trained the first BiLSTM on 30 tokens at a time. In the generation notebook, I asked `create_seed()` for 20 and `generate_paragraphe()` for 30. The input had the expected shape, but the first ten rows contained only zeros. Each time I generated a word, I dropped one token and added one. Even a hundred words later, the window would still contain just 20 tokens.

I now set `WORD_CONTEXT_SIZE = 30` once and pass it to both functions as `nb_words_in_seq`. The second BiLSTM still uses the previous 15 sentences.

You can check the change immediately after preparing the seed, before generating any text.

```python
tokens = " ".join(sentences_list).split()
assert len(sentences_seed) == WORD_CONTEXT_SIZE == 30
assert sentences_seed == tokens[-WORD_CONTEXT_SIZE:]
print(" ".join(sentences_seed[:10]))
```

This checks that the seed contains the last 30 tokens of the passage in order. To see how those ten tokens affect the model, I would compare its next-word probabilities for the two inputs before sampling. The comparison below keeps the candidates fixed to isolate the two changes to the selector.

## 4. What if the seed is too short?

I tried a five-token window with three words, `mara regarde nolan`. Here is what the original function gave me.

> regarde nolan mara regarde nolan

I had filled the window with the French word *le*, intending to leave it in any unused positions. Then I overwrote every position, working backwards through the input. After reading the first word, I reached index `-1`. Python gave me the last word again.

With a 30-token window, an input of 15 to 29 tokens silently repeated part of the text. With fewer than 15, the loop eventually ran out of valid negative indices and raised `IndexError`.

I want every word in the initial window to come from the passage, in its original position. So I now ask for at least 30 tokens, the same number I used during training. If the passage is too short, `create_seed()` raises a `ValueError` that tells me how many tokens I supplied and how many I need. Otherwise, I keep the last 30 tokens. The function still returns both the text and the list of tokens.

Here is a quick check using the same function with its default window. It needs no trained model.

```python
words = [f"word{i}" for i in range(31)]

try:
    create_seed(" ".join(words[:29]))
except ValueError as error:
    print(error)
else:
    raise AssertionError("A 29-token seed should have been rejected.")

for size in (30, 31):
    text, tokens = create_seed(" ".join(words[:size]))
    assert tokens == words[size - 30:size]
    assert text == " ".join(tokens)
```

## 5. Why did three tokens take 79 predictions?

I asked the word generator to write a very short sentence. For this test I used a stand-in for the model that always gave me the same three tokens.

> mara hésite .

The text looked right. The last three tokens in the rolling window were also correct. Then I counted the calls to `predict()`. There were 79.

The loop had room for 79 predictions because I had set `max_words` to 80 and subtracted one. After the period, my `is_punct` flag stopped the code from adding words. The loop kept calling the model and sampling the next word. I was throwing away 76 predictions.

I moved the stopping condition to the end of the loop. The order matters here. I want the period in the sentence I return and in the context I pass to the next prediction.

```python
# Keep the punctuation in both the text and the next context.
generated += " " + next_word
sentence = sentence[1:] + [next_word]
if next_word in ponctuation:
    break
```

| Result with a fixed sequence of predictions | Original loop | Early exit |
| --- | --- | --- |
| Returned text after trimming the leading space | `mara hésite .` | `mara hésite .` |
| Last three tokens in the window | `mara`, `hésite`, `.` | `mara`, `hésite`, `.` |
| Calls to `predict()` | 79 | 3 |

I kept the length limit unchanged for this test. Without punctuation, setting `max_words` to 5 still produced four tokens in both runs. That is a separate question.

Each discarded prediction also involved a call to the random sampler. Stopping early changes where the next candidate starts in the random sequence. Even with the same random seed, later candidates can differ.

## 6. What happens when I ask for one word?

The last line of the punctuation test caught my eye. With `max_words=5` and no punctuation, the generator stopped after four tokens. So I tried the smallest useful request. I asked for one token and got an empty string. The model had never been called.

I had subtracted one from `max_words` before entering the loop. Python already gives me five iterations with `range(5)`, one for each index from 0 to 4. Each iteration adds one new token. The words in the seed provide context and do not count towards this limit.

I kept the parameter name for compatibility. In this example, `max_words` counts newly generated tokens, including punctuation. The loop now starts with `for _ in range(max_words):`. The stop condition from the previous section still applies.

| Test input | Previous loop | Revised loop |
| --- | ---: | ---: |
| No punctuation, `max_words=1` | 0 tokens | 1 token |
| No punctuation, `max_words=5` | 4 tokens | 5 tokens |
| No punctuation, `max_words=80` | 79 tokens | 80 tokens |
| A period on the third prediction, `max_words=80` | 3 tokens | 3 tokens |

There is a useful boundary case here. If the fifth prediction is a period and the limit is five, the sentence now ends with that period. If no punctuation appears, generation stops after the fifth token without adding any punctuation.

## 7. What if I leave out the context length?

I had already fixed the example in section 3. It explicitly passed 30 to both functions. Then I checked what would happen if I left out that argument. Only `create_seed()` used 30 by default. The other three functions still used 20.

That difference can put two words in the same position. With a 30-token seed and a window of 20, the first token goes to index `-10`. The twenty-first goes to index `10`. Both indices refer to the same row of the input array. I tried this with 30 distinct tokens and found ten rows with two active entries each.

I now use `nb_words_in_seq=WORD_CONTEXT_SIZE` in all four function definitions. Inside the functions I keep passing `nb_words_in_seq=nb_words_in_seq` so that an explicit choice travels all the way to the word generator. The window still needs to match the trained model.

Python evaluates defaults when it executes a function definition. After changing a default in Jupyter, I rerun the definition before checking it.

```python
from inspect import signature

for fn in (
    create_seed,
    generate_phrase,
    define_phrases_candidates,
    generate_paragraphe,
):
    size = signature(fn).parameters["nb_words_in_seq"].default
    print(f"{fn.__name__:<28} {size}")
    assert size == WORD_CONTEXT_SIZE == 30, fn.__name__
```

## 8. Why did the second run start two sentences later?

Suppose I want to try two temperatures on the same passage. I run the generator, change the temperature and run it again. Did I give the model the same passage twice?

I numbered 15 sentences from P01 to P15 and used a stand-in for the models to generate P16 and P17. Then I called `generate_paragraphe()` again with the same list. The second run started at P03.

I had written `sentences_list = sentences_seed`. Both names referred to the same list. As the generator shifted the sentences to make room for P16 and P17, it also changed the list I had prepared for the next experiment.

I now copy the list once at the beginning of each call, before the loop.

```python
# Advance the context without changing the original seed.
sentences_list = sentences_seed.copy()
```

A shallow copy is enough here. The sentences are strings, and the loop replaces entries in the list.

| What I checked | Original | With a copy |
| --- | --- | --- |
| Context for the first prediction | P01 to P15 | P01 to P15 |
| Context for the second prediction | P02 to P16 | P02 to P16 |
| Original list after two predictions | P03 to P17 | P01 to P15 |
| Context at the start of the next run | P03 to P17 | P01 to P15 |

The second row matters. I still want the next sentence to take P16 into account. When I start a new experiment, I want to go back to P01. Both runs now start from the same passage, while sampling can still produce different continuations.

## 9. Did I use batch normalization?

I went back to [notebook 1](<1 - generate sentence.ipynb>) to train the word model again. The very first cell stopped at this line.

```python
from keras.layers.normalization import BatchNormalization
```

Python could not find `keras.layers.normalization`. Keras still provides [`BatchNormalization`](https://keras.io/api/layers/normalization_layers/batch_normalization/) under `keras.layers`. Before updating the import, I searched the original notebook for the name. It appeared just once, in the import itself.

In `bidirectional_lstm_model()`, I follow the bidirectional LSTM with dropout, a dense layer and a softmax activation. I can simply delete the unused import. The architecture stays the same.

To check this change, I rerun the first cell on its own. It should finish without a traceback. This check covers the imports only. Training comes later.

## 10. Do I need a trained French model to build the vocabulary?

In 2018, I used `spacy.load("fr")`. When I ran that cell again, I got error `E941`. [spaCy 3 dropped shortcuts for trained pipelines](https://spacy.io/usage/v3#migrating). The error message suggested loading `fr_core_news_sm`. Before downloading it, I looked at what I actually used in notebook 1.

My `create_wordlist()` function reads `word.text` for each token, skips a few specific whitespace strings and converts the rest to lowercase. It never asks spaCy for a lemma, a part of speech or a sentence boundary. I can use [the French tokenizer that comes with spaCy](https://spacy.io/usage/models#languages) on its own.

```python
import spacy

# Tokenize the text using French rules.
nlp = spacy.blank("fr")
```

I picked a line from Mara’s dialogue to check how the tokenizer handles the apostrophe.

```python
print([token.text.lower() for token in nlp("Ne sois pas inquiet, s'exclame Mara.")])
```

I got nine tokens.

```text
['ne', 'sois', 'pas', 'inquiet', ',', "s'", 'exclame', 'mara', '.']
```

The apostrophe stays with the `s`. As in the original seed in notebook 3, `s'` and `exclame` occupy two positions in the context. The comma and the period each occupy one.

How well does that hold up across all 52 chapters? Once I have built `wordlist`, I can count the sequences without allocating the training arrays or writing the vocabulary to disk.

```python
print("Chapters", len(file_list))
print("Tokens", len(wordlist))
print("Vocabulary", len(set(wordlist)))
print("Sequences", len(range(0, len(wordlist) - seq_length, sequences_step)))
```

Here is what I found when I ran the same count on the novel.

| What I counted | 2018 | 2027 | Change |
| --- | ---: | ---: | ---: |
| Chapters listed | 52 | 52 | 0 |
| Tokens after filtering | 172,134 | 171,964 | −170 |
| Distinct tokens | 11,485 | 11,470 | −15 |
| Next-word training examples | 172,104 | 171,934 | −170 |

I worked out the 2018 token count from the 172,104 sequences printed in the original notebook. With a window of 30 and a step of one, the first 30 tokens provide the initial context. Each remaining token gives me one word to predict. That also explains why the two rows show the same drop of 170.

The vocabulary is smaller by 15 entries. That is a net difference. I could have gained some entries and lost others. For example, splitting a single word into two familiar tokens would add a position to the text and could remove an entry from the vocabulary.

I compared the 52 chapter files on my Mac with the copies in the Git tag `v2018`. All 52 matched byte for byte. The notebook read them in the same numerical order as in 2018. I used spaCy 3.8.21 for the new run.

That rules out changes to the checked-in chapters as an explanation for the gap. Changes in tokenization are one possible cause. To pinpoint the differences, I would need the original token stream or a reproduction of the old preprocessing.

## 11. Where does the vocabulary go?

Notebook 1 assigns each token an integer. When the word model predicts an index, notebook 3 needs the same mapping to turn it back into a word. Even two vocabularies of the same size can give different indices to `mara`. I need to keep the vocabulary and the model trained with it together.

The original notebook set `save_dir = 'save'`. On a fresh checkout, the directory was missing. Python can create `words_vocab.pkl` when it opens the file for writing, but the parent directory has to exist first. I added one line just before the file is opened.

```python
os.makedirs(save_dir, exist_ok=True)
```

This creates the directory on the first run and reuses it on later runs. The existing write step still replaces `save/words_vocab.pkl` if it is already there.

The notebook prints the vocabulary size before it writes the file. After the cell finishes, I can check the file and both directions of the mapping.

```python
assert os.path.getsize(vocab_file) > 0
assert len(vocab) == len(vocabulary_inv) == len(set(wordlist))
assert all(vocabulary_inv[i] == token for token, i in vocab.items())
print(vocab_file, len(vocab))
```

## 12. Do all the one-hot vectors have to fit in memory?

I printed the first three training examples. Each window contains 30 tokens. Here are the last few positions in each window and the token that follows.

| End of the input | Next token |
| --- | --- |
| … n’ est habitée que par des | `incapables` |
| … est habitée que par des incapables | `!` |
| … habitée que par des incapables ! | `la` |

The target moves into the next input as the window advances. The exclamation mark gets a turn as a prediction target, just like any word.

With the current vocabulary, my 2018 code would give every token a row of 11,470 Boolean values, with a single entry set to one. The position of that entry is exactly the index I already have in `vocab`. How much space would it take to store just the position?

| Arrays for the current corpus | Shape of the inputs | Shape of the targets | Combined size |
| --- | --- | --- | ---: |
| One-hot, one byte per Boolean | (171934, 30, 11470) | (171934, 11470) | 56.94 GiB |
| Token IDs, four bytes per integer | (171934, 30) | (171934,) | 20.33 MiB |

The first size is a calculation. I can get it by multiplying 171,934 examples by 31 positions and 11,470 bytes per position. There is no need to allocate those arrays. Both sizes cover the two arrays alone. The text, Python lists, model weights and training batches use additional memory.

```python
# Store token IDs and expand them to one-hot vectors per batch.
X_ids = np.array(
    [[vocab[word] for word in sentence] for sentence in sequences],
    dtype=np.int32,
)
y_ids = np.array([vocab[word] for word in next_words], dtype=np.int32)
```

I can check the first three examples by reading the tokens back through `vocabulary_inv`.

```python
print(X_ids.shape, y_ids.shape)
print(f"{(X_ids.nbytes + y_ids.nbytes) / 2**20:.2f} MiB")
print([vocabulary_inv[i] for i in y_ids[:3]])

for i in range(3):
    assert [vocabulary_inv[j] for j in X_ids[i]] == sequences[i]
    assert vocabulary_inv[y_ids[i]] == next_words[i]
```

Here is what I got on my Mac.

```text
(171934, 30) (171934,)
20.33 MiB
['incapables', '!', 'la']
```

Both checks passed for all three examples. I recovered every token in each 30-token window and the correct target. I updated the explanation in notebook 1 to give the count for this run, 171,934 training examples. I use *token* because even the exclamation mark is a target.

An ID tells me which column to set to one. The numerical order of the IDs says nothing about the meaning of the words. The next check is to expand a batch of IDs into one-hot vectors and compare those vectors with the original encoding.

## 13. Do I get the same zeros and ones?

The second training example starts with `non` and ends with `incapables`. Its target is `!`. In the original loop, I used `vocab["!"]` to decide which column to set to one in the second row of the target matrix. Now I have that column number in `y_ids[1]`.

I use [`tf.one_hot`](https://www.tensorflow.org/api_docs/python/tf/one_hot) to do the same thing for every ID in a batch. The last dimension spans the whole vocabulary, even if a particular batch contains only a few different words.

```python
import tensorflow as tf

def encode_batch(input_ids, target_ids):
    """Convert one batch of token IDs to one-hot vectors."""
    X = tf.one_hot(input_ids, depth=vocab_size, dtype=tf.float32)
    y = tf.one_hot(target_ids, depth=vocab_size, dtype=tf.float32)
    return X, y
```

I can check this before training. I take the first 32 examples in their original order and encode them twice. The reference loop starts from the text in `sequences` and `next_words`. The new function starts from the stored IDs. Both use the current vocabulary, so this comparison isolates the encoding step from the tokenization changes in section 10.

```python
def check_first_batch():
    n = 32
    X_ref = np.zeros((n, seq_length, vocab_size), dtype=bool)
    y_ref = np.zeros((n, vocab_size), dtype=bool)

    for i, sentence in enumerate(sequences[:n]):
        for t, word in enumerate(sentence):
            X_ref[i, t, vocab[word]] = True
        y_ref[i, vocab[next_words[i]]] = True

    X, y = encode_batch(X_ids[:n], y_ids[:n])
    np.testing.assert_array_equal(X.numpy(), X_ref)
    np.testing.assert_array_equal(y.numpy(), y_ref)
    print("X", X.shape, "y", y.shape)
    print("OK - All inputs and targets match.")

check_first_batch()
```

I ran the check on my Mac with the first 32 sequences from the novel.

```text
X (32, 30, 11470) y (32, 11470)
OK - All inputs and targets match.
```

All 11,378,240 values matched across the 960 input vectors and 32 target vectors. Wherever the original loop produced `False` or `True`, TensorFlow produced `0.0` or `1.0`, respectively.

I put `encode_batch()` at the end of data preparation, just before *Build Model*. Defining the function creates no one-hot vectors. I can call it on a batch and check the result before I even build the network.

The two new tensors together take 43.40 MiB for this batch. The reference arrays and temporary copies used for this check take additional memory. I keep this check separate from the training loop.

## Before rebuilding the word model

Can a bidirectional LSTM see the word I want it to predict? In the first example, both directions get the same 30 tokens. One starts with the dialogue dash. The other starts at the end of the window, with `des`. The target, `incapables`, is outside that window. It first appears in the input of the *next* example, when the target is `!`.

I used 256 units in each direction. [Keras concatenates the two outputs](https://keras.io/api/layers/recurrent_layers/bidirectional/), giving me 512 values per example. I applied dropout at a rate of 0.6 to that vector during training. A dense layer and a softmax then gave me one probability per token in the vocabulary.

### How many parameters did I actually train?

In [the original notebook](https://github.com/campdav/Text-Generation-using-Bidirectional-LSTM-and-Doc2Vec-models/blob/d5f751e4bd3aad02fb906ba7a26b355874b6c4af/1%20-%20generate%20sentence.ipynb), I wrote that the model had nearly 61 million trainable parameters. When I checked the Keras summary just above that sentence, I found 29,939,421.

| Quantity | 2018 saved summary | Expected with the current vocabulary |
| --- | ---: | ---: |
| Vocabulary size | 11,485 | 11,470 |
| Bidirectional LSTM | 24,047,616 | 24,016,896 |
| Dense layer | 5,891,805 | 5,884,110 |
| Total trainable parameters | 29,939,421 | 29,901,006 |

With one-hot inputs, the vocabulary size determines the width of both the input and the output. I can check the count without allocating a single weight.

```python
def count_word_model_params(vocab_size, units):
    per_direction = 4 * units * (vocab_size + units + 1)
    output = (2 * units + 1) * vocab_size
    return 2 * per_direction + output

assert count_word_model_params(11485, 256) == 29_939_421
assert count_word_model_params(11470, 256) == 29_901_006
```

What would it take to get close to 61 million? With the old vocabulary and **512 units per direction**, I get 60,915,933 parameters. That calculation alone cannot tell me where my original estimate came from.

### What should stay the same?

I remember trying several architectures in 2018. I no longer remember why I settled on this one. In [the article I wrote at the time](https://medium.com/@david.campion/text-generation-using-bidirectional-lstm-and-doc2vec-models-1-3-8979eb65cb3a), I mentioned using a high dropout rate to keep training from diverging early. That gives me a clue about the problem I was trying to solve. I still cannot say why I chose exactly 0.6 or what led me to use ReLU.

For the first run I want to keep the 30-token window, 256 units per direction, ReLU and the 0.6 dropout rate. That gives me a reference for later experiments. I can then change one setting at a time and measure the effect.

The code specifies `activation="relu"` but leaves the activation of the gates to Keras. For example, [Keras 2.1.5](https://faroit.com/keras-docs/2.1.5/layers/recurrent/) defaulted to `hard_sigmoid`, while [Keras 3](https://keras.io/api/layers/recurrent_layers/lstm/) defaults to `sigmoid`. The saved summary gives me the layer sizes, but it does not identify the exact Keras version or gate activation used in 2018.

## 14. Passing the learning rate to Adam

I set `learning_rate = 0.001` in the parameter cell. My original call to Adam passed that value as `lr`. The [current Keras API](https://keras.io/api/optimizers/adam/) names the argument `learning_rate`.

```python
optimizer = Adam(learning_rate=learning_rate)
```

The name on the left belongs to Adam. The name on the right refers to the variable in the notebook. The value stays at 0.001.

I rebuilt the model on my Mac. With 11,470 tokens in the vocabulary, Keras reported 24,016,896 parameters in the bidirectional LSTM and 5,884,110 in the dense layer. All 29,901,006 parameters were trainable, exactly as calculated. The summary shows the layer sizes. I can check the learning rate separately.

```python
assert md.count_params() == 29_901_006
assert np.isclose(float(md.optimizer.learning_rate.numpy()), learning_rate)
```

## 15. What shape does the model expect?

Keras printed a warning just before the summary. I had passed `input_shape` to `Bidirectional`. For a [Sequential model](https://keras.io/guides/sequential_model/#specifying-the-input-shape-in-advance), Keras recommends declaring the input at the start of the model. I already import `Input` in the first cell.

```python
model = Sequential()
model.add(Input(shape=(seq_length, vocab_size)))
model.add(Bidirectional(LSTM(rnn_size, activation="relu")))
```

In section 13, encoding 32 sequences gave me an input tensor of shape `(32, 30, 11470)`. Why do I leave out the 32 here? [The input shape describes one example](https://keras.io/api/layers/core_layers/input/). Each example has 30 positions, with one vector of 11,470 values at each position. The model can also accept a smaller batch at the end of the dataset.

After rerunning the function definition and rebuilding `md`, I can check the shapes and the parameter count. The first dimension, `None`, leaves the batch size open.

```python
assert md.input_shape == (None, seq_length, vocab_size)
assert md.output_shape == (None, vocab_size)
assert md.count_params() == 29_901_006
```

The input declaration adds no trainable parameters. Rebuilding the model initializes fresh weights, so I make this change before training.

## 16. Reading the model summary

I revised the two passages around `md.summary()` in notebook 1. Before the code, I use the first window from the novel to explain what each direction can read. After the code, I replace my old estimate of 61 million parameters with a calculation the reader can check against the printed summary.

The key to reading the table is `(None, 512)`. The first dimension allows the batch size to vary. The second combines 256 values from each direction. The dense layer uses all 512 values to score each possible next token, including punctuation.

Take the score for `!`. It has 512 weights and one bias. The same calculation applies to every entry in the vocabulary. With 11,470 entries, the dense layer has 11,470 × 513 = 5,884,110 parameters. Adding the 24,016,896 parameters of the bidirectional LSTM gives **29,901,006**. Dropout and softmax add no trainable parameters.

The same weights are used for every example in the batch. Changing the batch size changes how many examples I process together, while the parameter count stays the same.

## 17. Did I set aside 10% or 1% for validation?

In the original notebook and [my 2018 article](https://medium.com/@david.campion/text-generation-using-bidirectional-lstm-and-doc2vec-models-1-3-8979eb65cb3a), I described shuffling the examples and taking 10% for validation. In the actual call to `fit()`, I passed `validation_split=0.01`. The saved training log settles the question. Of the 172,104 examples, Keras used 170,382 for training and 1,722 for validation.

The order also matters. With arrays, Keras reserves the **last** examples before shuffling the training set. Both the [Keras 2.1.5 documentation](https://faroit.com/keras-docs/2.1.5/models/sequential/) and the [current documentation](https://keras.io/api/models/model_training_apis/) describe this behavior. My examples follow the order of the novel, so the validation targets come from its final pages.

For the first run, I keep the 1% split I actually used. I split the arrays of IDs before making batches, so I can shuffle the training examples separately and pass the validation data explicitly to `fit()`.

```python
# Reserve the end of the novel for validation before shuffling.
validation_fraction = 0.01
split_at = int(len(X_ids) * (1 - validation_fraction))

X_train_ids, X_val_ids = X_ids[:split_at], X_ids[split_at:]
y_train_ids, y_val_ids = y_ids[:split_at], y_ids[split_at:]

print("Training", X_train_ids.shape, y_train_ids.shape)
print("Validation", X_val_ids.shape, y_val_ids.shape)
```

| Run | Total examples | Training | Validation |
| --- | ---: | ---: | ---: |
| 2018, saved log | 172,104 | 170,382 | 1,722 |
| 2027, calculated from the current arrays | 171,934 | 170,214 | 1,720 |

### What happens at the boundary?

With a 30-token window and a step of one, the last training input and the first validation input share 29 positions in the text. The last training target becomes the final token of the first validation input. I can check both facts before shuffling.

```python
assert np.array_equal(X_train_ids[-1, 1:], X_val_ids[0, :-1])
assert y_train_ids[-1] == X_val_ids[0, -1]
```

The first validation target is the next token after that shared context. A random split of these overlapping windows would put neighboring passages on both sides throughout the novel. Keeping the final passage together limits this overlap to the boundary. I also built the vocabulary from all 52 chapters. This gives me a way to monitor training on the end of this novel. To measure performance on a new book, I would need a separate evaluation.

## 18. When should I build the one-hot vectors?

I have 170,214 training examples to shuffle. A full batch of 32 examples occupies just 3,968 bytes as integer IDs. The same batch takes 43.40 MiB once I expand it into 32-bit one-hot vectors. I want to shuffle while the examples are still small.

I use [`tf.data.Dataset`](https://www.tensorflow.org/api_docs/python/tf/data/Dataset) to pair each input with its target. When I shuffle the pairs, the order of the 30 tokens within each input stays intact. I reshuffle the training examples at each pass and keep the validation examples in the order of the novel.

```python
def make_dataset(inputs, targets, batch_size, *, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((inputs, targets))

    if shuffle:
        ds = ds.shuffle(buffer_size=len(inputs), reshuffle_each_iteration=True)

    # Expand the token IDs only after grouping them into batches.
    ds = ds.batch(batch_size, drop_remainder=False)
    return ds.map(encode_batch).prefetch(1)

train_ds = make_dataset(X_train_ids, y_train_ids, batch_size, shuffle=True)
val_ds = make_dataset(X_val_ids, y_val_ids, batch_size)
```

I apply `encode_batch` after `batch`. At that point, each element of the dataset is a whole batch. I use [`prefetch(1)`](https://www.tensorflow.org/api_docs/python/tf/data/Dataset#prefetch) so TensorFlow can prepare the next batch while the model processes the current one. The shuffle buffer, the active batch and TensorFlow itself also use memory.

What happens to the examples left over at the end? With `drop_remainder=False`, each set gets one smaller batch. This is where the variable batch dimension in section 15 comes in.

| Set | Examples | Full batches of 32 | Examples in the last batch | Total batches |
| --- | ---: | ---: | ---: | ---: |
| Training | 170,214 | 5,319 | 6 | 5,320 |
| Validation | 1,720 | 53 | 24 | 54 |

Before training, I can inspect the first batch of each dataset. I know which examples should come first in the validation set, so I can recover the IDs from the one-hot vectors and compare both the inputs and the targets with the original arrays.

```python
def check_batches():
    X, y = next(iter(train_ds))
    print("Training", len(train_ds), "batches", X.shape, y.shape)

    X, y = next(iter(val_ds))
    print("Validation", len(val_ds), "batches", X.shape, y.shape)

    np.testing.assert_array_equal(tf.argmax(X, axis=-1).numpy(), X_val_ids[:batch_size])
    np.testing.assert_array_equal(tf.argmax(y, axis=-1).numpy(), y_val_ids[:batch_size])
    print("OK - First validation batch matches the original IDs.")

check_batches()
```

I ran this check on my Mac. TensorFlow reported 5,320 training batches and 54 validation batches. In both sets, the first batch had input shape `(32, 30, 11470)` and target shape `(32, 11470)`. I recovered all 960 input IDs and all 32 target IDs from the first validation batch in the original order.

### How long might one epoch take?

Before I commit to a full run, I want to time a few updates. I build a fresh model with `bidirectional_lstm_model(seq_length, vocab_size)` and its own Adam optimizer. The model I plan to train, `md`, stays out of this experiment.

I limit the trial to 12 training batches and 4 validation batches using [`Dataset.take()`](https://www.tensorflow.org/api_docs/python/tf/data/Dataset#take). The trial model learns from all 12 training batches. I exclude the first two training batches and the first validation batch from the timing averages to reduce the effect of initialization.

| Phase | Batches in the trial | Batches timed after warm-up | Batches in one epoch |
| --- | ---: | ---: | ---: |
| Training | 12 | 10 | 5,320 |
| Validation | 4 | 3 | 54 |

I time the two phases separately with [Keras batch callbacks](https://keras.io/guides/writing_your_own_callbacks/). Training includes a backward pass and an optimizer update. Validation only evaluates the model. I multiply each mean batch time by the corresponding number of batches in an epoch and add the two estimates.

This gives me a rough estimate for one pass through both datasets. It excludes startup and checkpoint writes. The last partial batches, interruptions and changes in sustained processing speed can all affect the actual time. I discard the trial model and check that the optimizer step counter on `md` stayed unchanged.

On my Mac with an M4 chip, I measured an average of 0.440 seconds per training batch and 0.151 seconds per validation batch. Using the unrounded averages, the script estimated **39 minutes and 11 seconds per epoch**, including validation. The Adam step counter on `md` read zero before and after the trial.

How long did an epoch take in 2018? The [saved training log](https://github.com/campdav/Text-Generation-using-Bidirectional-LSTM-and-Doc2Vec-models/blob/d5f751e4bd3aad02fb906ba7a26b355874b6c4af/1%20-%20generate%20sentence.ipynb) jumps from epoch 4 to epoch 6. The eight recorded durations have a median of 6 hours and 16 minutes. If the M4 sustains the pace of this short trial, I could run all nine epochs of the [original experiment](https://medium.com/@david.campion/text-generation-using-bidirectional-lstm-and-doc2vec-models-1-3-8979eb65cb3a) in about 5 hours and 53 minutes. I still need to time a full epoch and see how many epochs the new run actually takes.

## 19. Did I wait two epochs or four?

I found two calls to [`EarlyStopping`](https://keras.io/api/callbacks/early_stopping/) in the original notebook. Inside `bidirectional_lstm_model`, I created a local list with this line.

```python
callbacks = [EarlyStopping(patience=2, monitor='val_loss')]
```

The function returned only the model. It never used or returned that list, so I can remove the line without changing the model or the training procedure. The training cell built its own list and passed it to `md.fit()`. That was the setting that counted. I keep the original patience of four consecutive epochs without a decrease in validation loss.

Why watch validation loss? Between epochs 4 and 9 in the saved log, training loss fell from 4.3317 to 3.1377 while validation loss rose from 5.6175 to 5.9954. By the end, the model was getting better at predicting the words it trained on and worse at predicting the words I had set aside. That gives me a reason to save the model when validation loss improves. The missing entry for epoch 5 means I cannot read its exact loss from the log.

## 20. Can I pick up where I left off?

At nearly 40 minutes per epoch, I want to know what I can recover from a saved model before I start a long run.

In 2018, I asked Keras to save a model every two epochs with `period=2`. Suppose the lowest validation loss occurs at epoch 5. I would have files for epochs 4 and 6 and miss the one I wanted. In the [current checkpoint API](https://keras.io/api/callbacks/model_checkpoint/), an integer passed to `save_freq` counts batches. With the default `save_best_only=False`, using `save_freq=2` would trigger 2,660 saves in a single training epoch with 5,320 batches.

For this trial I ask Keras to check the validation loss at the end of each epoch and save the whole model when the loss improves. I use a temporary directory inside `save` so the trial exercises the same disk without touching the vocabulary or any earlier checkpoints.

```python
path = Path(temp) / "best.keras"
checkpoint = ModelCheckpoint(
    filepath=str(path),
    monitor="val_loss",
    mode="min",
    save_best_only=True,
    save_weights_only=False,
    save_freq="epoch",
)
```

I give the trial model one training batch and one validation batch. One update is enough for Adam to create its running estimates. I then load the [complete `.keras` file](https://keras.io/api/models/model_saving_apis/model_saving_and_loading/) and check three things.

1. The model weights and every optimizer variable match exactly, including the step counter.
2. Both models assign the same probabilities to the same validation batch with dropout disabled, within a relative tolerance of `1e-5` and an absolute tolerance of `1e-7`.
3. After I remove the temporary file, the reloaded model can train on one more batch. Its Adam counter should advance from 1 to 2 while the counter on `md` stays unchanged.

This trial checks one save and one restart. It leaves two separate decisions for the full run. I want the best validation result for text generation and the latest completed epoch if I need to resume training. They can be different epochs. To continue the same early stopping schedule, I also need to track how long it has been since validation loss last improved.

On my Mac, the temporary file occupied 342.2 MiB. All weights and Adam variables matched exactly. The largest absolute difference between the two sets of probabilities was zero. Adam's counter reached 1, stayed at 1 after reloading and advanced to 2 on the next batch. On `md` it stayed at zero. The test removed the temporary file.

TensorFlow also reported [repeated tracing](https://www.tensorflow.org/guide/function#controlling_retracing). Building a new graph takes time. In these short trials I created several models and called `fit()` on each. That could explain the warning. I will check whether it recurs while a single model processes successive batches.

## 21. Which epoch should I keep?

Imagine that the lowest validation loss occurs at epoch 5 and that training stops at epoch 9. To try the model on a conversation between Mara and Nolan, I would start with epoch 5. To continue training from the last completed epoch, I would need epoch 9. I can keep both without saving a separate model for every epoch.

For each new run, I create a directory and copy the vocabulary I used to encode the novel. That way, I can still interpret the model's output if a later run assigns different IDs to the words. Each [checkpoint](https://keras.io/api/callbacks/model_checkpoint/) has its own subdirectory.

```python
from datetime import datetime
from pathlib import Path
from shutil import copyfile
from keras.callbacks import CSVLogger

run_dir = Path(save_dir) / datetime.now().strftime("words-%Y%m%d-%H%M%S")
run_dir.mkdir()
copyfile(vocab_file, run_dir / "words_vocab.pkl")

best_path = run_dir / "best" / "model.keras"
last_path = run_dir / "last" / "model.keras"
best_path.parent.mkdir()
last_path.parent.mkdir()

callbacks = [
    ModelCheckpoint(str(best_path), monitor="val_loss", mode="min",
                    save_best_only=True),
    ModelCheckpoint(str(last_path), save_freq="epoch"),
    CSVLogger(str(run_dir / "history.csv")),
    EarlyStopping(monitor="val_loss", mode="min", patience=4),
]

print("Run directory", run_dir)
```

| File in the run directory | What I keep |
| --- | --- |
| `words_vocab.pkl` | A copy of the vocabulary saved in section 11. |
| `best/model.keras` | The complete model from the epoch with the lowest validation loss so far. |
| `last/model.keras` | The complete model from the most recent checkpoint, updated after each epoch. |
| `history.csv` | The [metrics for each epoch](https://keras.io/api/callbacks/csv_logger/), including training and validation loss. |

At the size I measured, the two model files together would take about 684.4 MiB. Running this cell creates the directories and copies the vocabulary. The model files and log appear during training. For a fresh run, I create a new directory. If the name already exists, `mkdir()` raises an error before I copy anything.

I keep the [four-epoch patience](https://keras.io/api/callbacks/early_stopping/) from section 19. By default, early stopping leaves `md` at the final epoch. To generate text with the best model, I will explicitly load `best/model.keras` and use the vocabulary from the same run in notebook 3.

After an interruption I would first check the optimizer step count against the log. When I resume, I need to supply the starting epoch and preserve the previous best loss and the number of epochs since it improved. Loading the model alone does not restore those callback decisions. An interruption partway through an epoch can still cost me the work since the last successful save.

## 22. Starting the first full run

The setup cell created `save/words-20270101-023522` on my Mac. I put the training call in the next cell so I can check the destination before starting the first epoch.

In 2018 I gave [`fit()`](https://keras.io/api/models/model_training_apis/#fit-method) two arrays, `X` and `y`. Now each batch in `train_ds` already contains both the inputs and the next words. The dataset shuffles the training examples at each pass, groups them into batches and encodes them. I set `shuffle=False` in the call to Keras because the dataset controls the order. The validation examples stay in the order of the novel.

I leave out `batch_size` because both datasets already yield batches. I also replace `validation_split=0.01` with `validation_data=val_ds`. I already set aside the last 1% in section 17. Keras can now take all 5,320 training batches and all 54 validation batches, including the two smaller batches at the end.

```python
if int(md.optimizer.iterations.numpy()) != 0:
    raise RuntimeError("Training has already started on this model.")

outputs = (best_path, last_path, run_dir / "history.csv")
if any(path.exists() for path in outputs):
    raise FileExistsError(f"Training files already exist in {run_dir}.")

history = md.fit(
    train_ds,
    validation_data=val_ds,
    epochs=num_epochs,
    callbacks=callbacks,
    shuffle=False,
    verbose=1,
)
```

I added two checks for an easy mistake in Jupyter. Running this cell twice could continue training a model that has already changed and overwrite the [CSV log](https://keras.io/api/callbacks/csv_logger/). The first check catches a model that has taken an optimizer step. The second catches existing output files even if I have since rebuilt the model. The vocabulary and empty directories are expected at this stage. I use this cell only to start a new run.

I keep the original limit of 50 epochs. The first progress bar should show `Epoch 1/50` and count up to 5,320 training batches. After validation, Keras can compare `val_loss` with the best value so far. Four consecutive epochs without improvement trigger early stopping. The first full epoch will tell me how close the short timing estimate came and give me the first saved models to check.

### What happened during the first six epochs?

The first epoch took 35 minutes and 55 seconds, including validation. My short trial had suggested 39 minutes and 11 seconds. The next four epochs finished within four seconds of one another.

| Epoch | Time | Training loss | Training accuracy | Validation loss | Validation accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 35 min 55 s | 6.2224 | 7.24% | 5.9652 | 10.35% |
| 2 | 35 min 20 s | 5.5019 | 12.99% | 5.7505 | 12.62% |
| 3 | 35 min 18 s | 5.0814 | 15.47% | 5.6622 | 14.24% |
| 4 | 35 min 21 s | 4.9790 | 17.35% | **5.5696** | **14.94%** |
| 5 | 35 min 17 s | 4.4983 | 19.19% | 5.6472 | 14.59% |
| 6 | 2 h 08 min 21 s | 4.2717 | 20.91% | 5.5779 | 14.88% |

At epoch 4 in 2018, I recorded a validation loss of 5.6175 and a validation accuracy of 15.74%. This time the loss at the same epoch was lower, yet the most probable token matched the next word less often. Cross-entropy depends on the probability assigned to the actual next token, even when another token ranks first. The vocabulary and validation examples also changed slightly between runs. I still need to read the generated sentences to judge the result.

Why did the early stopping counter keep going at epoch 6? Validation loss fell from 5.6472 to 5.5779, but the value to beat was 5.5696 at epoch 4. That left two completed epochs without a new minimum. The progress bar for epoch 7 showed training metrics only.

### Why did epoch 6 take over two hours?

The median of the first five epochs was 35 minutes and 20 seconds. Epoch 6 took an extra 1 hour, 33 minutes and 1 second. TensorFlow printed 23 `SEVERE STARVATION` warnings during that epoch in the output I captured. The individual messages describe batches already waiting in the [prefetch buffer](https://www.tensorflow.org/guide/data_performance#prefetching). The longest reported wait lasted 562 seconds, from about 06:26:58 to 06:36:20 in Paris on January 1, 2027.

These are elapsed times in the buffer. They do not measure how long the computer slept. I can check the macOS power log for a matching sleep and wake before drawing a conclusion. I left the dataset and model settings unchanged.

### How will I know when to move on?

The notebook still showed epoch 7 in progress when I checked `history.csv`. The last entry already started with `6`. The [epoch index starts at zero](https://keras.io/guides/writing_your_own_callbacks/), so I had the results of seven complete epochs. Both model archives were present. The best checkpoint was dated 05:00 and the latest one 09:42.

With the settings in section 21, I can reconstruct the patience counter from the CSV. I find the **first** occurrence of the lowest validation loss and count how many complete epochs follow it. An equal value leaves the counter running. The seventh epoch brought it to 3 out of 4. If the eighth epoch fails to beat 5.5696282386779785, I expect training to stop at the end of that epoch. Otherwise the counter goes back to zero.

I can also follow the log from a separate terminal with `suivre_entrainement.py`. The script reads complete lines every ten seconds and reports the best epoch and the current count. It applies the four-epoch patience and the limit of 50 epochs from this run. It never calls Keras. Once it reports that the stopping criterion has been met, I check that the training cell in Jupyter has returned without an error before loading the best model.

The monitor reported a validation loss of 5.856475 at the end of epoch 8. The minimum was still 5.569628 at epoch 4. Epochs 5 through 8 had all failed to improve on it, so the counter reached 4 out of 4. The monitor found both archives in `save/words-20270101-023522`, each measuring 342.2 MiB.

### Can three more correct predictions mean a worse score?

| Epoch | Training loss | Training accuracy | Validation loss | First choice correct out of 1,720 |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 4.9790 | 17.35% | 5.5696 | 257 (14.94%) |
| 7 | 4.0703 | 22.62% | 5.6932 | 260 (15.12%) |

Suppose the next word in the book is *Mara*. The model ranks *Nolan* first on both attempts. It gives *Mara* a probability of 20% on the first attempt and 2% on the second. Both predictions count as a miss. The second costs more in cross-entropy because the model gave the actual word ten times less probability. That is one way accuracy can rise while the loss gets worse.

After four passes through the novel, Adam had already made 21,280 updates. The 170,214 training windows in each pass overlap heavily. Consecutive windows in the original text have 29 of their 30 positions in common. The widening gap between training and validation loss suggests that the model is starting to overfit. I want to keep the checkpoint at the lowest validation loss and try it on several fixed passages before drawing conclusions about the dialogue.

### What would I change first?

I would first test [a smaller model](https://www.tensorflow.org/tutorials/keras/overfit_and_underfit). I can halve the number of units in each direction without changing how I prepare the inputs or select the next word. A separate experiment would keep the original 256 units and learn a [128-dimensional embedding](https://keras.io/api/layers/core_layers/embedding/) for each token. That variant would take integer IDs in both the training and generation notebooks.

| Proposed comparison | Units per direction | Trainable parameters |
| --- | ---: | ---: |
| Current one-hot model | 256 | 29,901,006 |
| Smaller one-hot model | 128 | 14,825,166 |
| Learned 128-dimensional embeddings | 256 | 8,140,750 |

These are parameter counts. I still need to measure the effect on validation loss and the text. I would keep the same vocabulary, split, learning rate, dropout, batch size and stopping rule. I would compare the best checkpoint from each run on the same prompts with the same sampling settings. If the difference is small, I would repeat the runs with several random seeds. Once I use the same final pages to choose between models, I need a separate, untouched passage for an independent test.

## 23. Can I reproduce the score from epoch 4?

The last model in memory and the model I want to try on a passage can be different. I left [`restore_best_weights`](https://keras.io/api/callbacks/early_stopping/) at its default value of `False`. After a normal return from `fit()`, `md` holds the weights from epoch 8. I want to keep those available for comparison.

In the next cell I [load the best checkpoint](https://keras.io/api/models/model_saving_apis/model_saving_and_loading/) into a separate variable, `best_model`. I use the history returned by `fit()` to find the first epoch with the lowest validation loss. I then [evaluate](https://keras.io/api/models/model_training_apis/#evaluate-method) the saved model on the same 1,720 examples in the same 54 batches.

```python
from keras.saving import load_model

best_epoch = int(np.argmin(history.history["val_loss"])) + 1
best_model = load_model(best_path)
scores = best_model.evaluate(val_ds, verbose=0, return_dict=True)

print("Epochs completed", len(history.epoch))
print("Best epoch", best_epoch)
print("Adam steps", int(best_model.optimizer.iterations.numpy()))
print("Validation loss", f"{scores['loss']:.6f}")
print("Validation accuracy", f"{scores['categorical_accuracy']:.2%}")
```

I expect eight completed epochs in the history and 21,280 Adam updates in the best checkpoint, four passes of 5,320 updates each. The reference loss is 5.569628 and the reference accuracy is 14.94%. The step count tells me when the checkpoint was saved. The two metrics tell me whether I can reproduce its recorded performance. This check uses the same validation passage that guided model selection.

I reloaded the checkpoint on my Mac. The training history contained eight completed epochs and the minimum occurred at epoch 4. Adam reported 21,280 updates. On the 1,720 validation examples, I measured a loss of 5.569628 and an accuracy of 14.94%. Both values matched the original run to the precision displayed.

I keep this cell in the notebook because it also creates `best_model` for the generation step. In my session it ran as `In [35]`. I can find it again by looking for `best_model = load_model(best_path)`, even if the execution number changes. Deleting the cell could go unnoticed while the [Jupyter kernel](https://jupyter-notebook.readthedocs.io/en/stable/examples/Notebook/Running%20Code.html) still holds that variable in memory.

## 24. What comes after “habitée que par des”?

In the [2018 notebook](https://github.com/campdav/Text-Generation-using-Bidirectional-LSTM-and-Doc2Vec-models/blob/d5f751e4bd3aad02fb906ba7a26b355874b6c4af/1%20-%20generate%20sentence.ipynb), I called `md.save()` immediately after training. Under *Generate phrase* I then loaded that file into `model`. Following those steps today would put the weights from epoch 8 back into the generation loop. The checkpoint I just verified came from epoch 4.

I can drop the old final save and replace the two loading cells with one. I check both directions of the token mapping against the vocabulary I saved with this run. The two dictionaries could have the same size and still disagree about the ID for a word. Once the mappings match, I give the existing generation loop a reference to `best_model`. I keep `md` available for comparison.

```python
import pickle

with (run_dir / "words_vocab.pkl").open("rb") as f:
    _, saved_vocab, saved_inv = pickle.load(f)

if saved_vocab != vocab or saved_inv != vocabulary_inv:
    raise ValueError("The saved vocabulary differs from the training vocabulary.")

model = best_model
x, _ = encode_batch(X_ids[:1], y_ids[:1])
probs = model(x, training=False)[0].numpy()

print(" ".join(sequences[0]))
print(f"Original next token  {next_words[0]}  {probs[y_ids[0]]:.3%}")
print("Top 5 predictions")
for i in np.argsort(-probs)[:5]:
    print(f"{vocabulary_inv[i]:<16} {probs[i]:.3%}")
```

I start with the first 30 tokens from section 12. In the novel the next word is *incapables*. I print the probability of that word even if it falls outside the five most likely tokens. Only the 30 input tokens go into the model. The target lets me look up the probability of the word I actually wrote. This is a training example, so the exercise shows how the model ranks possible continuations on a familiar passage. I read the probabilities before applying temperature or drawing a token at random.

Here are the model’s first five choices for the line addressed to the governor in *Artistes et Phalanges*.

| Rank | Token | Probability |
| ---: | --- | ---: |
| 1 | artistes | 1.367% |
| 2 | deux | 1.182% |
| 3 | apprentis | 1.159% |
| 4 | hommes | 1.063% |
| 5 | kaurocs | 0.918% |

The five displayed probabilities add up to 5.689%. The model gave *incapables* 0.016%. If I follow its first choice, I get “votre cité n’est habitée que par des artistes”. The grammar works. The insult in the original line is much harder to hear. When several words fit the sentence, which ones preserve what the speaker is trying to do?

## 25. What happens to “incapables” at a temperature of 0.34?

I have just seen that the model assigns 1.367% to *artistes* and 0.016% to *incapables*. Then I found the line `next_index = sample(preds, 0.34)` in my [original generation loop](https://github.com/campdav/Text-Generation-using-Bidirectional-LSTM-and-Doc2Vec-models/blob/d5f751e4bd3aad02fb906ba7a26b355874b6c4af/1%20-%20generate%20sentence.ipynb). How much does that one number change the chances of picking the word I wrote?

At temperature 1, the ratio of these two probabilities is about 85 to 1. At temperature 0.34, I raise that ratio to the power of 1/0.34. The normalization factor cancels because both tokens share the same denominator.

| Temperature | Approximate probability of *artistes* relative to *incapables* |
| ---: | ---: |
| 1.50 | 19 to 1 |
| 1.00 | 85 to 1 |
| 0.70 | 575 to 1 |
| 0.34 | 480,000 to 1 |

These are estimates from the rounded percentages on screen. To find the actual probability of drawing either token, I need the whole distribution over 11,470 tokens. Lowering the temperature gives more weight to the leading candidates. It cannot move *incapables* ahead of *artistes* for this particular input.

### Separating the calculation from the draw

The original function took the logarithm of each probability, divided by the temperature, applied the exponential and normalized the result. For a positive probability `p` and temperature `T`, the first three steps give `p ** (1 / T)`. A [logarithm of zero](https://numpy.org/doc/stable/reference/generated/numpy.log.html) can produce a warning, and at very low temperatures every exponential can round to zero.

I divide all probabilities by the largest one before raising them to the power of `1 / T`. The largest weight is now 1, so at least one weight survives. The common scaling factor cancels when I normalize. A token with zero probability keeps a weight of zero.

```python
def temperature_probs(preds, temperature=1.0):
    p = np.asarray(preds, dtype=np.float64)
    if p.ndim != 1 or p.size == 0:
        raise ValueError("Expected a non-empty probability vector.")
    if not np.isfinite(p).all() or p.min() < 0 or p.max() == 0:
        raise ValueError("Invalid probabilities.")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive.")

    weights = (p / p.max()) ** (1.0 / temperature)
    return weights / weights.sum()


def sample(preds, temperature=1.0):
    p = temperature_probs(preds, temperature)
    return int(np.random.multinomial(1, p).argmax())
```

I keep the original [multinomial draw](https://numpy.org/doc/stable/reference/random/generated/numpy.random.multinomial.html). This explains the slightly surprising `argmax()` in the last line. With one draw, the result contains a single 1. The index of that 1 tells me which token was sampled. Applying `argmax()` directly to the probabilities would always pick a most likely token.

### Checking the calculation

With probabilities of 0.8 and 0.2, the odds are 4 to 1. At a temperature of 0.5 they become 16 to 1. I can check the result without drawing any words.

```python
np.testing.assert_allclose(temperature_probs([0, 0.8, 0.2], 0.5), [0, 16 / 17, 1 / 17])
np.testing.assert_allclose(temperature_probs(probs, 1.0), probs, rtol=1e-5, atol=0)
```

I use `verifier_temperature.py` in a temporary cell to compare the two formulas on the full prediction from section 24. It reports the rank of *incapables*, each word’s probability, the combined probability of the top five and the ratio between the two words. It restores the NumPy random state after checking the draw so I can run the test without changing the next sample.

### What did the model actually assign to each word?

On my Mac, *incapables* ranked **918th out of 11,470**. Both formulas agreed at all four temperatures. The script computed each ratio from the full probabilities before rounding the values for display.

| Temperature | *artistes* | *incapables* | Top five combined | Ratio of *artistes* to *incapables* |
| ---: | ---: | ---: | ---: | ---: |
| 1.50 | 0.42677% | 0.02159844% | 1.884% | 19.76 |
| 1.00 | 1.36742% | 0.01556848% | 5.690% | 87.83 |
| 0.70 | 3.49078% | 0.00583811% | 13.494% | 597.93 |
| 0.34 | 15.91819% | 0.00003057% | 48.599% | 520,754.41 |

Rounding 0.01556848% to 0.016% in the first estimate made a visible difference once I raised the ratio to the power of 1/0.34. At that temperature I would expect to draw *incapables* roughly once in 3.27 million independent attempts starting from this exact passage. Yet the probability of picking a token outside the top five is still 51.401%. I have to distinguish the chance of recovering my particular word from the chance of getting a surprise.

## 26. Which 30 tokens should start the generation?

In the original notebook, I used the sentence “nolan avance sur le chemin de pierre et grimpe les marches .” It contains 12 tokens. I filled the other 18 positions with the token `a`. Since `a` is a word in the vocabulary, the model received 18 occurrences of a real word before it reached Nolan.

For the first run with the revised sampler I start with the window from section 24. I already know the distribution for its next token. I copy the sequence before the loop starts moving the window.

```python
sentence = list(sequences[0])
if len(sentence) != seq_length:
    raise ValueError(f"Expected {seq_length} tokens, got {len(sentence)}.")

generated = " ".join(sentence)
np.random.seed(2018)
print(generated)
```

The passage gives the model its context. The number 2018 sets the starting state of [NumPy’s shared random generator](https://numpy.org/doc/stable/reference/random/generated/numpy.random.seed.html), which `sample()` uses. I chose it for this demonstration so I can repeat the draw sequence under the same conditions. The original notebook did not specify that number. This setting also affects subsequent calls to the shared generator.

I leave the following cell at 100 new tokens and a temperature of 0.34. The printed text begins with the 30 tokens I supplied. The first generated token follows *des*. From the second draw onward, the probabilities depend on the words already sampled. To repeat the experiment I run both cells in order. Running only the generation loop again continues from the last window.

### Would I keep this dialogue?

The first three tokens the model added were *deux apprentis .*. Read with the prompt, the line ends “votre cité n’est habitée que par des deux apprentis”. Either *par deux apprentis* or *par des apprentis* would work grammatically here. The model combined the two. The first choice, *deux*, had ranked second in the distribution I inspected in section 24.

The next speaker says “mais il y a été loin”. Who is *il*, and how does that answer the complaint about the city? A few lines later I get “je ne vous pas” and “le temps de temps”. I would keep none of this exchange. Removing spaces before punctuation would leave those problems intact. I also left the unfinished ending out of my assessment because the loop stopped at a fixed token count.

The validation score in section 23 measured what happened when I supplied a passage from the book before each prediction. Here the second prediction already depends on *deux*, a word I never wrote at this position. After 30 draws the entire window consists of generated tokens. These two exercises ask different questions of the same model.

### Does the choice of the next word explain the problem?

I can compare ways of choosing the next word without training again. I keep the epoch 4 model and all 30 prompt tokens fixed. In a temporary cell, `comparer_generation.py` prints five continuations of 40 tokens each.

| Trial | How I choose each next token | NumPy seed |
| --- | --- | ---: |
| A | Highest probability at every step | — |
| B | Sample at 0.34 | 2018 |
| C | Sample at 0.34 | 2027 |
| D | Sample at 0.70 | 2018 |
| E | Sample at 0.70 | 2027 |

If the original `generated` text is still available, I check that B reproduces its first 40 generated tokens. Then I read each continuation with the prompt. Does it finish the sentence grammatically? Can I tell what the next speaker is responding to? Where does the first clear break occur?

I compare B with C to see how much changes with a different draw at the original temperature. I compare B with D and C with E to see what happens at a higher temperature. A shows what happens if I remove random sampling. Once two continuations choose different words, they also give the model different inputs. Five samples from one passage can reveal specific failures. I would need several passages to judge how often they occur.

### What happened in the five continuations?

B reproduced the first 40 generated tokens of the original cell exactly. All five trials used the same weights from epoch 4. The years in the output identify the two random seeds.

A gave me a plausible ending to the complaint addressed to the governor, “votre cité n’est habitée que par des artistes.” The next sentence, “Il se retourne vers la jeune fille”, could fit the scene. Then “je ne sais pas” appeared four times in the space of 40 tokens. I can get this repetition even when I always take the most probable word.

Changing the draw at 0.34 gave me “des artistes et s’est pas au moins” in C. At 0.70, D gave me “nous devons voit les personnes”. E had the beginning of a reply, “des artistes, des artistes, lui répond la vieille femme”. The next sentence began “il la citadelle vient de s’arrive”. None of the five continuations sustained the exchange. I would stop tuning the temperature on this passage.

### Does the last epoch read differently?

In section 24 I changed which saved model I used for generation. The original notebook used the final weights. I now have two sets from the same run. Epoch 4 gave the lowest validation loss, while epoch 8 was the last one completed. I can change just that choice and read A against A, B against B, and so on.

I use this temporary cell in the same session, with the original `md` still in memory. I check for 42,560 optimizer steps before making a prediction. I pass the script a copy of the notebook’s names so that only the script sees `md` under the name `best_model`. Setting `generated` to `None` skips the check against the 100-token text from epoch 4.

```python
from pathlib import Path
from runpy import run_path

def compare_epoch_8():
    assert int(md.optimizer.iterations.numpy()) == 8 * len(train_ds)
    run_path(
        str(Path.home() / "Downloads" / "comparer_generation.py"),
        init_globals=dict(globals(), best_model=md, generated=None),
        run_name="__main__",
    )

compare_epoch_8()
```

The prompt comes from the first training example. If the last model recovers “incapables !”, it may simply remember more of this passage. I would also want to hear it continue a passage from the validation set before choosing a model for the dialogue experiment.

### Could I finish the sentence at epoch 8?

I read the first three generated tokens after “votre cité n’est habitée que par des” in each trial. I kept the spaces between tokens so I could see exactly where the model put the punctuation.

| Trial | Epoch 4 | Epoch 8 |
| --- | --- | --- |
| A | `artistes . il` | `… je suis` |
| B | `deux apprentis .` | `… mais ce` |
| C | `artistes et s’` | `… je suis` |
| D | `hypothèse madame .` | `tous les toits` |
| E | `artistes , des` | `chose pour ça` |

A tells me the most about the first prediction. Both models saw exactly the same 30 tokens and I took the most probable token each time. At epoch 4 the speaker calls the inhabitants *artistes*. At epoch 8 the speaker trails off, then says “je suis sûr que je suis désolé”. A character might hesitate before insulting someone. I kept reading to see what the hesitation would lead to. After the next dialogue dash, “je suis désolé” appears again. The complaint about the city disappears.

B and C also start with an ellipsis at epoch 8. D gives me “par des tous les toits” and E gives me “par des chose”. None of the five recovers *incapables*. More importantly, I found no continuation that sustained the exchange. These trials all start on the same line of the novel, so I cannot tell how often that happens elsewhere.

I keep `best/model.keras` from epoch 4 as my reference. Its validation loss was 5.569628, compared with 5.856475 at epoch 8. I keep `last/model.keras` for the training record. I can leave both comparison cells out of the notebook and keep the original 100-token example.

There is a useful distinction here for notebook 3. In A at epoch 4, I could keep the first sentence even though the next few lines fall apart. In notebook 3 I generate several candidate sentences and select one. The selector can only choose among the lines it receives. When I try a passage from the validation set, I want to read the candidates before I see the ranking. Would I accept any of them as the next line of dialogue? If so, which one did the selector pick?

## 27. Where does one sentence end?

I finished notebook 1 with a complaint addressed to the governor. How many sentences did I give the word model when I asked it to finish that line? The 30 tokens included one complete sentence and most of the next one.

In [notebook 2](<2 - select next sentence.ipynb>), I want one vector per sentence. The second BiLSTM will read 15 of those vectors and predict the sixteenth. In notebook 3, I can then compare that prediction with the candidates from the word model. The selected line joins the conversation and becomes part of the context for the next round.

### Which rules did I use in 2018?

The [original notebook](https://github.com/campdav/Text-Generation-using-Bidirectional-LSTM-and-Doc2Vec-models/blob/d5f751e4bd3aad02fb906ba7a26b355874b6c4af/2%20-%20select%20next%20sentence.ipynb) reported 12,273 sentences across 52 chapters. I kept its list of chapters, their order and the rules in `create_sentences()`. I treat a period, question mark, exclamation mark, colon or the single ellipsis character `…` as a boundary. I keep the closing punctuation with the preceding tokens. A colon can split a line of dialogue into two examples.

Two details matter when I compare the token totals with section 10. The function skips an isolated closing mark. It also starts afresh in each chapter, so it drops any remaining words after the last closing mark. I want to know how much text that leaves out before I decide whether to change either rule.

### Preparing the sentences

In section 1.1 I replace the `LabeledSentence` import with the two classes used in the [Gensim example](https://radimrehurek.com/gensim/models/doc2vec.html). I will use `TaggedDocument` to pair each sentence with its label in section 1.2.

```python
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
```

I use the same [French tokenizer](https://spacy.io/usage/models#languages) as in notebook 1. The punctuation rule in my own function still decides the boundaries.

```python
import spacy
nlp = spacy.blank("fr")
```

I used to call `np.array(sentences).shape[0]` just to count the sentences. The first two lists already have different lengths. [NumPy raises a ValueError](https://numpy.org/doc/stable/release/1.24.0-notes.html#expired-deprecations) when I try to build a regular array from them. I only need the length of the outer list. I keep `sentences_label = []` above the chapter loop and preserve the original labels.

```python
for i in range(len(sentences)):
    sentences_label.append("ID" + str(i))
```

### A quick check before training

```python
assert len(sentences) == len(sentences_label)
print("Chapters", len(file_list))
print("Sentences", len(sentences))
print("Tokens in sentences", sum(map(len, sentences)))

for i in range(2):
    print(sentences_label[i], len(sentences[i]), " ".join(sentences[i]))
```

I checked the counting and labeling logic on the 32 opening tokens from notebook 1. I expect `ID0` to contain 12 tokens ending in *plus !* and `ID1` to contain 20 ending in *incapables !*. The 2018 tokenizer kept *celui-là* together. This time I saw *celui* and *-là* as separate tokens. Both readings can put the sentence boundary at the same place. The count of 12,273 is a historical comparison point for the full run.

### Did the sentence count change?

The check returned 52 chapters and 12,273 sentences. That is exactly the number printed in 2018. The opening lines also matched the two lengths I expected.

| Tag | Tokens | Last two tokens |
| --- | ---: | --- |
| `ID0` | 12 | `plus !` |
| `ID1` | 20 | `incapables !` |

I counted 171,952 tokens in the sentences. The word model started with 171,964 tokens from the same 52 chapters. Where did the other 12 go?

I can account for the difference by replaying the split at each chapter boundary. The temporary check in `verifier_decoupage.py` applies the four whitespace exclusions from notebook 1. It compares each complete sentence, in order, against the list in memory and its tagged document. It prints the chapter, position and text of every isolated closing mark and any unfinished tail. The totals alone cannot tell me which of these cases occurred in the novel.

### Which 12 tokens did I leave out?

I checked all 52 chapters. Every one of the 12,273 documents matched its sentence and its tag. All 12 excluded tokens were punctuation marks. The splitter had just started a new sentence and encountered another closing mark before the first word. The check found no unfinished tokens at the ends of the chapters.

| Tokens in the word stream | Isolated marks | Unfinished chapter endings | Tokens in the sentences |
| ---: | ---: | ---: | ---: |
| 171,964 | 12 | 0 | 171,952 |

I keep the original rule for this run. Counting a bare punctuation mark as a sentence would give it a vector of its own and use up one of the 15 positions in the next model’s context.

## 28. What does Doc2Vec receive?

When a character says “Non !” twice in a conversation, I have two occurrences of the same words. I want to be able to refer to each occurrence separately. In section 1.2, I give each sentence one tag, using its position in the novel. Tags identify the examples. The order of the list tells me which sentence comes next.

The original `LabeledLineSentence` class wrapped two lists I already had in memory. I can replace the class with a list of [tagged documents](https://radimrehurek.com/gensim/models/doc2vec.html#gensim.models.doc2vec.TaggedDocument) that I can iterate over again when I train. The brackets around `label` give Gensim a list containing a single tag. With `strict=True`, Python reports a length mismatch instead of stopping at the end of the shorter list.

```python
documents = [
    TaggedDocument(words=words, tags=[label])
    for words, label in zip(sentences, sentences_label, strict=True)
]
```

I can now run the temporary check from section 27. I leave the training cells untouched until I settle one more question.

### How many times did the model see each sentence?

In the [2018 training cell](https://github.com/campdav/Text-Generation-using-Bidirectional-LSTM-and-Doc2Vec-models/blob/d5f751e4bd3aad02fb906ba7a26b355874b6c4af/2%20-%20select%20next%20sentence.ipynb), I printed a message at each iteration of an outer loop. That gave me 20 messages. Inside the loop I passed `epochs=model.iter` to `model.train()`. The [epochs argument](https://radimrehurek.com/gensim/models/doc2vec.html#gensim.models.doc2vec.Doc2Vec.train) counts passes through the corpus within one call.

So the code requested `20 × model.iter` passes. The log tells me the number of calls. It does not record the value of `model.iter`. Before running the revised cell I need to decide how many passes I want and make that number explicit.

## 29. How many passes should I ask for?

I checked [Gensim 3.4.0, published on March 1, 2018](https://pypi.org/project/gensim/3.4.0/). Its [Doc2Vec constructor](https://github.com/piskvorky/gensim/blob/3.4.0/gensim/models/doc2vec.py) passed the training options to [BaseWordEmbeddingsModel](https://github.com/piskvorky/gensim/blob/3.4.0/gensim/models/base_any2vec.py). That class set `epochs=5` by default, and its `iter` property returned `self.epochs`. With that release, my 20 calls would have requested 100 passes over the novel. I did not record the installed version, so I cannot establish the exact historical count.

I also found `negative=5` in the same constructor. Setting `hs=1` left that value in place. I checked this combination again with Gensim 4.4.0. Creating a Doc2Vec model with `dm=0, hs=1` and leaving `negative` unspecified gave me `hs=1` and `negative=5`.

### Choosing a baseline

In the original explanation I said I wanted 20 epochs of distributed bag of words (PV-DBOW) with hierarchical softmax. I use that description as my starting point here. I make three choices explicit.

- I call `train()` once for 20 passes. Gensim can decrease the learning rate from 0.025 to 0.001 over the entire run.
- I set `hs=1` and `negative=0` to use hierarchical softmax alone.
- I use a single worker instead of eight to remove variation from worker scheduling. I set the seed to 1. This does not guarantee identical results across Python sessions or identical vectors on repeated inference.

The [Gensim documentation](https://radimrehurek.com/gensim/models/doc2vec.html) describes these options. I keep 500 dimensions, every word in the corpus, and no subsampling of frequent words. With `dm=0` and `dbow_words=0`, the model learns to predict words from the document tag. The old `window=10` setting applies to local word contexts, which this configuration does not train. It has no bearing on the 15 sentences the second BiLSTM will read.

```python
def train_doc2vec_model(documents, epochs):
    model = Doc2Vec(
        vector_size=500, dm=0, dbow_words=0, window=10,
        hs=1, negative=0, min_count=0, sample=0.0,
        alpha=0.025, min_alpha=0.001,
        workers=1, seed=1, epochs=epochs,
    )
    model.build_vocab(documents)
    model.train(documents, total_examples=model.corpus_count, epochs=model.epochs)
    return model
```

### Saving the model

I give this run its own directory under `save`. I check the order of the tags, the token count and the numerical values before saving the model. The same directory can later hold the inferred vectors and the sentence predictor trained on them. Section 2 will need to load `d2v_path` instead of the old `./data/doc2vec.w2v`.

```python
from datetime import datetime
from pathlib import Path
from time import perf_counter

sentence_run_dir = Path(save_dir) / datetime.now().strftime("sentences-%Y%m%d-%H%M%S")
sentence_run_dir.mkdir(parents=True, exist_ok=False)
d2v_path = sentence_run_dir / "doc2vec.model"

start = perf_counter()
d2v_model = train_doc2vec_model(documents, epochs=20)
print(f"Training time {perf_counter() - start:.1f} s")

assert d2v_model.dv.index_to_key == sentences_label
assert d2v_model.corpus_total_words == sum(map(len, sentences))
assert np.isfinite(d2v_model.dv.vectors).all()
d2v_model.save(str(d2v_path))

print("Document vectors", d2v_model.dv.vectors.shape)
print("Tokens per epoch", d2v_model.corpus_total_words)
print("Saved model", d2v_path)
```

I tested this code with Gensim 4.4.0, NumPy 2.5.5 and SciPy 1.18.1 on a synthetic corpus of 12,273 tagged documents and 171,952 tokens. A callback counted one training call and 20 completed epochs. I reloaded the file and compared the tag order, all 12,273 vectors of 500 dimensions and the hierarchical softmax weights. They matched exactly. This checks the training and saving code. To judge what the model learns from the novel, I still need to compare real sentences.

## 30. What did Gensim ignore?

The run on the Mac took 4.2 seconds to build the vocabulary and train the model. The notebook printed 12,273 vectors of 500 dimensions, 171,952 tokens per pass and the path `save/sentences-20270101-121606/doc2vec.model`. It also printed this line.

```text
Exception ignored in: 'gensim.models.word2vec_inner.our_dot_float'
```

Why would Word2Vec appear here? The distributed bag of words code in Doc2Vec uses a dot product routine from the Word2Vec module. The [Gensim issue about this message](https://github.com/piskvorky/gensim/issues/3665) describes a collision between a valid result and an error signal. Two vectors can have a dot product of exactly −1. In the affected routine, [Cython treats that value as an error](https://cython.readthedocs.io/en/latest/src/userguide/language_basics.html#error-return-values).

I checked the source shipped in the [Gensim 4.4.0 package for Python 3.12 on Apple Silicon](https://pypi.org/project/gensim/4.4.0/#files). In `word2vec_inner.c`, the single-precision wrapper checks for −1, reports the exception and returns zero on that path. In `doc2vec_inner.pyx`, the training code uses the result to calculate the update. A zero is finite, so the check I ran before saving could pass even if the calculation went wrong.

This is a plausible explanation for the message. The output cannot tell me how many updates were affected or how much the resulting vectors changed. I keep this file for diagnosis and leave the original output visible.

### Can I recover the same vectors and find the original sentence?

I use `verifier_doc2vec.py` in a temporary cell. It loads a separate copy of the saved model and compares its document vectors, tags, vocabulary, Huffman tree and output weights with those in memory. An exact match checks the save and reload operation. It cannot certify the arithmetic that produced those weights.

For a second check I follow the [retrieval exercise in the Gensim tutorial](https://radimrehurek.com/gensim/auto_examples/tutorials/run_doc2vec_lee.html#assessing-the-model). I take 64 sentences spaced through the novel, excluding those whose tokens occur together with the same counts in another sentence. For each one I give the model the words without the tag. I rank the 12,273 learned document vectors by cosine similarity to the newly inferred vector.

I use the same sentences for 20 and 100 inference passes, decreasing the learning rate from 0.025 to 0.001 each time. The learned weights stay fixed. I count how often the original tag comes first or in the first five and record the median rank. I also read the three closest neighbors of the line addressed to the governor, `ID1`. Finding a sentence in the training corpus and choosing a convincing answer to that sentence are different tasks.

### What did the 64 sentences tell me?

The saved model matched the one in memory. All 12,273 document vectors were finite and nonzero. Their values, the tag order, the vocabulary, the Huffman tree and the output weights survived the round trip. Gensim 4.4.0 reported `FAST_VERSION 1`, one training call and 20 configured epochs. The check cannot measure the effect of the earlier dot product error. I keep this run for the next experiment with that limitation in mind.

| Inference passes per sentence | First place | Top five | Median rank | Time for 64 sentences |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 64/64 | 64/64 | 1 | 0.02 s |
| 100 | 64/64 | 64/64 | 1 | 0.08 s |

I got the same perfect retrieval score on a synthetic corpus made by shuffling arbitrary token names. I could recognize a particular combination of tokens there too, even though the sentences had no story to tell. This gives me a reason to use the cheaper setting for now. I still need a separate way to judge whether a line makes sense in a conversation.

I looked again at the line that ends in *incapables !* Here are its nearest neighbors among the vectors learned during training.

| Tag | Cosine similarity | What caught my attention |
| --- | ---: | --- |
| ID720 | 0.562 | A city in flames. I can make a connection between *ville* and *cité*. |
| ID6528 | 0.527 | Both speakers use *croire que*. |
| ID983 | 0.504 | A line about an old legend. I find the connection harder to see. |

These are possible associations. The first score alone cannot tell me which words led to it. None of the three scores measures how well the line answers the speaker.

## 31. Which vectors will the second network see?

In the [original second notebook](https://github.com/campdav/Text-Generation-using-Bidirectional-LSTM-and-Doc2Vec-models/blob/d5f751e4bd3aad02fb906ba7a26b355874b6c4af/2%20-%20select%20next%20sentence.ipynb), I inferred the vector of every sentence in the book. I wanted to process the sentences in the novel the same way I would process a new candidate with no document tag. I keep that idea.

In 2018 I asked for 10,000 inference steps at a fixed learning rate of 0.001. I have yet to test that setting in this run. I start with 20 inference passes, decreasing the learning rate from 0.025 to 0.001, as in the 64-sentence check. These are parameters of [inference](https://radimrehurek.com/gensim/models/doc2vec.html#gensim.models.doc2vec.Doc2Vec.infer_vector). A change here does not retrain Doc2Vec. I will need the same settings for the context and candidates in notebook 3.

For ID1, I now compare two lists. I first look for the three nearest learned vectors to the learned vector of ID1. Then I look for the three nearest inferred vectors to its inferred vector. The retrieval test in section 30 compared an inferred vector with the learned vectors, a different question. In both new lists I exclude ID1 itself.

I save the inferred matrix in `sentence_vectors.npz` beside `doc2vec.model`, with the tags and inference settings. I also save a fingerprint of the model file, the ordered token lists and the settings. When I rerun the cells, I can reuse the same matrix. If any of these inputs has changed, the code stops before overwriting the earlier result. I use cosine similarity for the neighbor lists and keep the original vector lengths for the BiLSTM.

## 32. Did the last sentence get a turn?

I had allocated one input and target row for every sentence. The first 15 sentences already form the context for the first prediction. With 12,273 sentences I have 12,258 valid targets. My old loop went up to, but excluded, `len(sentences) - 15 - 1`. I filled 12,257 rows, missed the final target and left 16 rows of zeros at the end of both arrays.

I can build the examples by taking 16 consecutive rows from the inferred matrix. The first 15 are the context. Row 16 is the target. I move forward by one sentence and repeat, keeping the chapter order from the original experiment. As before, a window can span two chapters.

| Example | Input | Target |
| --- | --- | --- |
| First | ID0 through ID14 | ID15 |
| Second | ID1 through ID15 | ID16 |
| Last | ID12257 through ID12271 | ID12272 |

[NumPy’s sliding window view](https://numpy.org/doc/stable/reference/generated/numpy.lib.stride_tricks.sliding_window_view.html) puts the window dimension last. I move it to the middle so each input contains 15 rows of 500 values. The input and target arrays share the original 23.4 MiB matrix at this stage. Keras may allocate additional memory later.

I checked the replacement cells in IPython using a synthetic corpus of the same size. I verified all 15 input positions and all 12,258 targets against the original matrix. The saved vectors reloaded exactly. Separate changes to the model file, the token lists and the learning rate each triggered the check without replacing the saved file.

I ran the cells on *Artistes et Phalanges*. The first and last windows matched the table. I got 12,258 examples, with shapes `(12258, 15, 500)` for the inputs and `(12258, 500)` for the targets.

## 33. What did I count as a correct prediction?

The first epoch in my [2018 notebook](https://github.com/campdav/Text-Generation-using-Bidirectional-LSTM-and-Doc2Vec-models/blob/d5f751e4bd3aad02fb906ba7a26b355874b6c4af/2%20-%20select%20next%20sentence.ipynb) ended with `val_acc: 0.0798`. Did I predict the right sentence almost 8% of the time? I had given Keras 500 numbers for each sentence. I had never asked it to choose a sentence.

I tried the old `metrics=["acc"]` setting in Keras 3.16.0. [Keras chooses an accuracy metric from the shapes of the two arrays](https://keras.io/api/models/model_training_apis/#compile-method). With 500 coordinates on both sides, the score tells me whether the largest coordinate falls in the same position in both vectors. A coordinate has no sentence ID attached to it.

I took a target vector starting with `(1.00, 0.99)` and set the other 498 coordinates to zero. I tried two predictions, leaving the same 498 zeros in place.

| First two coordinates of the prediction | Accuracy | Cosine similarity |
| --- | ---: | ---: |
| (0.99, 1.00) | 0 | 0.99995 |
| (1.00, −0.99) | 1 | 0.01005 |

Swapping two nearly equal numbers cost me the whole point. Changing the sign of the second number gave me a perfect score for a vector almost perpendicular to the target.

I keep [LogCosh](https://keras.io/api/losses/regression_losses/#logcosh-class) as the loss that Adam minimizes. I replace `acc` with the [cosine similarity metric](https://keras.io/api/metrics/regression_metrics/#cosinesimilarity-class). Higher is better here. In notebook 3, the same ordering comes from minimizing cosine distance. Changing the displayed metric leaves the training objective intact.

### What can the network see?

For the first prediction the two LSTMs read the same 15 sentences in opposite directions. The backward pass starts at ID14. Only the target contains ID15.

I keep 512 units in each direction, ReLU, a dropout rate of 0.5 and a linear output with 500 coordinates. I specify the input shape with `keras.Input`, pass 0.0001 to Adam as `learning_rate` and take the vector dimension from the data. As in notebook 1, I leave the gate activation at the current Keras default. I removed the unused imports and the local callback list that never reached `fit`.

| Layer | Calculation | Trainable parameters |
| --- | --- | ---: |
| Bidirectional LSTM | 2 × 4 × 512 × (500 + 512 + 1) | 4,149,248 |
| Dropout | No weights | 0 |
| Linear output | (1,024 + 1) × 500 | 512,500 |
| **Total** | | **4,661,748** |

I ran sections 2 and 3 together in IPython on the synthetic corpus with Keras 3.16.0 and TensorFlow 2.22.1 on CPU. The model returned two finite vectors of 500 values and the Adam counter stayed at zero. On a separate copy I trained on one batch of 30 examples and checked both validation measures against NumPy on another batch. The weights, Adam variables and predictions survived a save and reload. One more batch advanced Adam from step 1 to step 2.

These checks tell me that the calculation works. The next question is whether the network can rank the actual continuation above other lines more often than a simple rule such as reusing the last sentence vector.

I ran the construction and preview cells on the Mac. The two inputs had shape `(2, 15, 500)`. The model returned two vectors of 500 values. Adam still showed zero updates.

## 34. Would I put the next line back in the right place?

Suppose I take two exchanges from *Artistes et Phalanges* and remove the last line from each. I hand the predictor the first passage and both endings. Which one does it choose? I ask the same question about the second passage, using exactly the same two endings.

If the predictor always prefers the same ending, it gets one answer right and one wrong. Even a very good guess about what a typical line in my book looks like will only get it halfway. To do better over many pairs it needs to change its ranking with the context.

### Where do I put the boundary?

I keep the last 10% of the examples for validation, as in the original experiment. Consecutive windows have 15 positions in common when I include the target. I now leave out the 15 windows that cross the boundary.

| Use | Examples | First input position | Last target |
| --- | ---: | --- | --- |
| Training | 11,017 | ID0 | ID11031 |
| Validation | 1,226 | ID11032 | ID12272 |

The first validation target is ID11047. The next training cell will need `X_fit` and `y_fit` with `validation_data=(X_val, y_val)`. The arrays named `X_train` and `y_train` in section 2 still contain all 12,258 examples.

I have kept sentence positions separate for the BiLSTM. Doc2Vec learned its representation from the entire book, including this validation passage. This limits what I can say about performance on unseen writing.

### Which alternatives do I offer?

I use every pair of validation examples whose 16 positions do not overlap. I discard pairs with identical tokenized endings and score each remaining pair in both directions. I compare cosine similarities, awarding half a point for a tie within `1e-12`. The two directions give a fixed prediction exactly 50% even when one ending is much more popular than the other.

I also report the score for endings 16 to 30 positions apart. I chose this range to look at nearby passages without sharing any input or target positions within a pair. A character's name might help me distinguish two chapters. Would it still help me choose between two lines in the same scene? Proximity alone cannot tell me where a scene begins or ends.

I compare the mean of the training targets, the last sentence vector, the mean of the 15 context vectors and the initial BiLSTM. I keep the same pairs for the trained model. The initial weights can change when I rebuild the network. The most useful comparison will be with the stronger of the two rules that use the context.

### Can I trust the calculation?

I ran the cells together on the synthetic corpus. The fixed predictor scored 50% on both sets of pairs. Supplying the target vectors themselves gave 100% and reversing their directions gave 0%. I checked the matrix calculation against a loop over individual comparisons on a smaller example with repeated lines and tied scores. The loss and mean cosine similarity also matched Keras evaluation. The notebook model kept its original weights and zero Adam steps.

The same 1,226 passages appear in many comparisons. I cannot count all those comparisons as independent observations. Recovering a line from two real alternatives is only a first test. In notebook 3 I will have to choose among lines the word model actually produces.

## 35. Can I pick the right line without reading the sentences in order?

Before the first Adam update, I got the following results on *Artistes et Phalanges*. Each percentage gives half credit for a tie.

| Predictor | LogCosh | Mean cosine | All pairs | Nearby |
| --- | ---: | ---: | ---: | ---: |
| Training mean | 0.004859 | 0.0689 | 50.00% | 50.00% |
| Last sentence | 0.009274 | 0.0443 | 57.09% | 54.85% |
| Mean of 15 | 0.005063 | 0.0971 | 63.06% | 55.85% |
| Untrained BiLSTM | 0.005388 | 0.0045 | 51.07% | 50.27% |

I could shuffle the 15 sentences in every passage and their mean would stay the same, apart from rounding. Yet that mean gave me the best ranking. It gained 5.97 percentage points over the last sentence alone on all pairs. When I restricted the comparison to nearby endings, the gain shrank to 1.00 point.

Perhaps the mean helps me recognize which characters or places a passage is about. The scores alone cannot tell me what it picks up. They do show how far I can get while ignoring sentence order. I want to know whether the BiLSTM can improve on 55.85% when both endings are close together in the book. I will also report its result against 63.06% on all pairs.

The lowest LogCosh came from the one predictor that never read the passage. It got exactly half the points in both comparisons. That gives me a reason to check which model I would actually take into notebook 3.

### Which epoch would each criterion select?

I keep the batch size of 30, the limit of 40 epochs and the [early stopping rule](https://keras.io/api/callbacks/early_stopping/) from my [2018 training cell](https://github.com/campdav/Text-Generation-using-Bidirectional-LSTM-and-Doc2Vec-models/blob/d5f751e4bd3aad02fb906ba7a26b355874b6c4af/2%20-%20select%20next%20sentence.ipynb). I stop after three consecutive epochs without a lower validation loss. The best nearby score is therefore the highest score among the epochs I actually ran. A better score on nearby pairs does not reset the patience counter.

I pass the training and validation arrays separately. Each epoch takes 368 training batches and 41 validation batches, including the two partial batches. At the end of the epoch I make one extra prediction pass over the validation examples. My [callback](https://keras.io/guides/writing_your_own_callbacks/) adds the two scores to the log before the [checkpoints](https://keras.io/api/callbacks/model_checkpoint/) and [CSV logger](https://keras.io/api/callbacks/csv_logger/) read it.

I replace the old five-epoch save interval with three complete models. I keep the lowest validation loss in `best_loss`, the highest nearby score in `best_nearby` and the most recent completed epoch in `last`. I put them in a new directory beside the Doc2Vec model, with the original scores in `baselines.json` and one row per completed epoch in `history.csv`.

I load both selected checkpoints, match their optimizer step counts to the log and score them again on the same passages. The checkpoint I select on nearby pairs has had several chances to beat the reference on those very pairs. I will treat a small lead as a reason to inspect examples before drawing any conclusion about the dialogue.

### Did the saving rules work?

I ran two short epochs on synthetic data with the full network, 67 training examples and 82 validation examples. The three archives reloaded, the logged scores matched and a repeated start left the existing files intact. In a separate check I supplied five epochs of controlled scores. The lowest loss came at epoch 2. The nearby score peaked at epoch 3 and tied again at epoch 5. Training stopped at epoch 5. The three files held the models from epochs 2, 3 and 5 respectively.

### What changed after the first epoch?

On my Mac, the first 368 updates and validation took 21 seconds. The mean validation cosine rose from 0.0045 to 0.0759. The network scored 56.40% on all pairs and 53.90% on nearby pairs. That was a gain of 5.33 and 3.63 percentage points over its initial weights. The mean of the 15 context vectors still led by 6.66 and 1.95 points respectively.

The progress bar showed a validation loss of 0.0049. That was already lower than the 0.005063 I got from the mean of 15, even though the network picked the original ending less often. I need the unrounded values in the log to compare consecutive epochs that both display 0.0049.

### What changed by epoch 9?

At epoch 9, the two comparisons gave me different answers. The BiLSTM scored 62.43% on all pairs, 0.63 percentage points behind the mean of 15. For endings 16 to 30 sentences apart it scored 58.02%, 2.17 points ahead. The mean validation cosine had reached 0.1239 and the displayed validation loss was 0.0048.

Would the network still have that local advantage if I shuffled the first 14 sentences in each passage and kept the last one in place? Both simple rules would give me the same predictions. I could then see how much the network's ranking depends on the order of the earlier sentences. For now, this is an intermediate result on the validation passage.

## 36. Did I keep the same model twice?

Training stopped after 12 epochs. I reloaded both checkpoints and scored them on the 1,226 validation passages.

| Predictor | LogCosh | Mean cosine | All pairs | Nearby |
| --- | ---: | ---: | ---: | ---: |
| Mean of 15 | 0.005063 | 0.0971 | 63.06% | 55.85% |
| Lowest validation loss, epoch 9 | 0.004798 | 0.1239 | 62.43% | 58.02% |
| Highest nearby score, epoch 12 | 0.004801 | 0.1230 | 62.73% | 58.10% |

The best nearby score came in the very epoch that triggered early stopping. The loss had gone three epochs without improving. My two selection rules picked different checkpoints, but the difference between them on nearby pairs was only 0.08 percentage points.

Both checkpoints beat the mean of 15 on nearby pairs. At epoch 12 the advantage was 2.25 points. On all pairs the mean still led by 0.33 points. I will keep the mean as a comparison when I try the selector on generated lines. These scores come from the same passage I used to choose the checkpoints.

### Does the order of the first 14 sentences help?

I leave the last sentence where it is. I shuffle the preceding 14 within each context and use the same shuffled inputs for both checkpoints. I repeat this 20 times with a local random generator seeded with 2018. The original targets, candidate pairs and tie rule stay fixed. The last sentence and the mean of the 15 vectors stay the same up to rounding.

I run `verifier_ordre.py` in a temporary cell after section 3.7. For each checkpoint I subtract the average score over the shuffles from the score in reading order. A positive gap means the original order helped on these comparisons. I also count how often the preference between two nearby lines changes, including changes to or from a tie. A model could change many decisions while gaining and losing roughly the same number of points.

The 20 shuffles reuse the same passages. They tell me how much the result varies with the shuffle. A drop could reflect the importance of which sentence was most recent before the last line. It would take another experiment to separate that effect from a longer dependency in the conversation.

## 37. What survived the shuffle?

I kept sentence 15 in place and shuffled the first 14 sentences in each of the 1,226 validation contexts. The 20 runs took 29.8 seconds on my Mac. Both checkpoints scored higher in reading order than in any of the 20 shuffles, on both sets of pairs.

| Epoch | Pairs | Reading order | Mean after shuffling | Range after shuffling | Gain in points |
| ---: | --- | ---: | ---: | ---: | ---: |
| 9 | All | 62.43% | 61.19% | 60.81–61.77% | +1.24 |
| 9 | Nearby | 58.02% | 56.67% | 56.11–57.11% | +1.34 |
| 12 | All | 62.73% | 61.51% | 61.07–62.17% | +1.22 |
| 12 | Nearby | 58.10% | 56.87% | 56.36–57.33% | +1.23 |

I calculated each difference before rounding the two percentages. That accounts for the last decimal place in the second row.

On nearby pairs, the shuffle changed 12.06% of the decisions at epoch 9 and 12.85% at epoch 12, including changes to or from a tie. Some choices improved and others got worse. The net advantage of reading order was much smaller than the share of decisions that changed.

I can now put three scores side by side for nearby pairs at epoch 12. Averaging the 15 vectors gave 55.85%. The network still scored 56.87% after shuffling, a lead of 1.02 points. Restoring the original order brought it to 58.10%, another 1.23 points. The last sentence was identical throughout. I have evidence that the arrangement of earlier sentences helped the network rank these lines. I still do not know how far back that advantage extends.

All 20 comparisons use the same validation passage and the same two checkpoints. The repeated shuffles tell me how consistent the effect was across those rearrangements. I still need to judge the dialogue when the candidates come from the word model.

### Does it matter where I shuffle?

I split the first 14 sentences into two groups of seven. For each passage I draw a permutation of seven positions. I apply it to sentences 1 through 7 while leaving the rest untouched. Then I start again from the original passage and apply the same permutation to sentences 8 through 14. Sentence 15 stays in place. This moves the same number of positions by the same distances in both trials.

I use `verifier_ordre_par_bloc.py` in a temporary cell after section 3.7. I compare the score drops over 20 paired trials for both checkpoints. Even if each shuffle has little effect on its own, the earlier experiment moved sentences across the boundary between the two groups. The two drops need not add up to the effect of shuffling all 14.

## 38. Which half of the passage benefits from reading order?

I ran the 20 paired trials on the same 1,226 contexts, keeping sentence 15 in place. The run took 57.5 seconds. Each drop below is the score in reading order minus the mean score after shuffling one group of seven.

| Epoch | Pairs | Reading order | Shuffle 1–7 | Drop in points | Shuffle 8–14 | Drop in points |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 9 | All | 62.43% | 62.40% | 0.03 | 61.86% | 0.57 |
| 9 | Nearby | 58.02% | 57.97% | 0.05 | 57.46% | 0.56 |
| 12 | All | 62.73% | 62.70% | 0.03 | 62.12% | 0.61 |
| 12 | Nearby | 58.10% | 58.09% | 0.01 | 57.54% | 0.56 |

On nearby pairs, shuffling sentences 8 through 14 cost more than shuffling sentences 1 through 7 in 19 of the 20 trials at epoch 9 and all 20 at epoch 12. The two checkpoints agree on where the order helped most in this comparison.

| Epoch | Nearby decisions changed by shuffling 1–7 | Nearby decisions changed by shuffling 8–14 |
| ---: | ---: | ---: |
| 9 | 3.18% | 7.13% |
| 12 | 4.21% | 7.30% |

The most telling number for me is 4.21%. At epoch 12, changing the order of the first seven sentences did change some choices. The gains and losses almost cancelled out. Those sentences were still present in every trial. They could still tell me who was speaking or where the conversation took place.

Shuffling all 14 sentences had cost 1.23 points on nearby pairs at epoch 12. Shuffling within either half cost 0.01 and 0.56 points respectively. Only the first experiment could move a line from the beginning of a passage to the position immediately before the last sentence. I cannot assign the remaining difference to any single cause. I will keep the 15-sentence context.

### How do I close notebook 2?

I rewrote the last Markdown cell after section 3.7. The [original conclusion](https://github.com/campdav/Text-Generation-using-Bidirectional-LSTM-and-Doc2Vec-models/blob/d5f751e4bd3aad02fb906ba7a26b355874b6c4af/2%20-%20select%20next%20sentence.ipynb) reported the duration and accuracy figures from the old training run. As I found in section 33, matching the index of the largest coordinate tells me very little about which line I would choose.

I now compare the selected checkpoint with the mean on both sets of pairs. Section 3.8 gives the results of the shuffle tests at epoch 12. I keep the details of the temporary checks here in sections 37 and 38.

I return to the governor at the end of the notebook. I wrote *incapables*. The word model once proposed *artistes*. I can tell which word was mine. To judge what the governor might say next, I want to read the alternatives before seeing how the two selectors rank them.

## 39. Can I load the two networks in a fresh session?

I will start notebook 3 with the word model from epoch 4 and the sentence predictor from epoch 12. I chose the second checkpoint for its score on nearby endings. The 0.08 point lead over epoch 9 on that passage gives me little reason to expect a visible difference in generated dialogue. I keep epoch 9 and the mean of 15 as comparisons.

I load the vocabulary from the word run and the Doc2Vec model from the parent directory of the sentence run. I also read the saved inference settings from `sentence_vectors.npz`. When several runs match, I choose the paths explicitly in the first code cell. I leave the saved models and the earlier generation functions untouched.

I can check the model shapes, the mapping in both directions and the sentence tags before producing a word. I then use the cached vectors to repeat the last 1,226 validation predictions. For epoch 12 I expect a loss of 0.004801 and a mean cosine of 0.1230. I read the 58.10% nearby score from the training log. Recomputing that score would also require the original masks that exclude identical endings.

I ran this check on the Mac. The loss and mean cosine matched the training log on all 1,226 validation windows. I can now use both networks in notebook 3 without training either of them again.

## 40. What might Nolan say next?

Mara has just told Nolan she may have seen a shadow. He has turned white. She tries to reassure him.

> — Ne sois pas inquiet, s’exclame Mara, confuse de la réaction de son ami. Il y a probablement une erreur.

When I read the next line, I want to know whether I can follow the conversation. Does Nolan believe her? Does he look for the shadow? Even a well-formed sentence could leave me wondering who is speaking.

For this first trial I return to the example in the [2018 notebook](https://github.com/campdav/Text-Generation-using-Bidirectional-LSTM-and-Doc2Vec-models/blob/d5f751e4bd3aad02fb906ba7a26b355874b6c4af/3%20-%20generate%20paragraph.ipynb). I keep its seven draws, temperature of 0.201 and limit of 80 tokens. I use the corrected 30-token window for every draw and set the NumPy seed to 2018. I expect that low temperature to limit the variety of replies. I want to see how many distinct lines I actually get.

I run `%run -i ~/Downloads/comparer_repliques.py` in a temporary cell after the model checks. The script reads `s1` through `s15` and uses four functions from my saved notebook in a separate namespace. It splits a joined elision such as *s’inquiète* and reports any substitution of an apostrophe or dialogue dash to match the vocabulary. It prints all seven draws in order. I can keep a letter, or decide I would keep none of them.

I count an exact repeat once and flag unfinished lines and isolated punctuation. I make no replacement draws. If I have at least two distinct complete candidates, I infer a Doc2Vec vector for each one, including its final punctuation. Both selectors use those same vectors. I compare each candidate by cosine similarity to two directions.

1. I take the arithmetic mean of the 15 context vectors, then normalize it.
2. I feed the same 15 vectors in reading order to the epoch 12 BiLSTM, then normalize its prediction.

Once I have made my choice, I call `reveler_classement()` in a second cell. It displays the stored scores without drawing another word or inferring another vector. A single exchange can tell me whether either selector picked a line I would keep. I will need more exchanges to see how often that happens.

### Which reply did I choose?

Before I saw the scores, I picked B.

> — Je ne sais pas…

I can hear Nolan saying it. Mara has just suggested that she might be mistaken. Nolan is still thinking about the Kaurocs. He has reason to doubt her reassurance.

I drew the same reply three times, as B, F and G. It occupied one place in the ranking. The seven draws left me with five distinct choices.

| Candidate | Mean of 15 | Rank | BiLSTM at epoch 12 | Rank |
| --- | ---: | ---: | ---: | ---: |
| A | −0.023875 | 5 | 0.014279 | 5 |
| B | 0.156120 | 3 | **0.181848** | **1** |
| C | 0.052712 | 4 | 0.018920 | 4 |
| D | **0.196491** | **1** | 0.069860 | 3 |
| E | 0.163580 | 2 | 0.117330 | 2 |

The mean picked D. It mentions the citadel and a young woman, but I cannot make sense of the sentence. The BiLSTM picked B. The two rankings swap B and D and leave the other three lines in place.

How much of the conversation did the network need to get this one right? B was the only line I could readily use. It was also the most frequent draw. A rule that always picked the most frequent reply would have made the same choice. I would like to try a passage with two plausible replies before drawing a conclusion about dialogue.

### Back in notebook 3

The comparison script used my saved word generator and ranked its output separately. I still need to check my own selection function in the paragraph loop.

I keep the original `generate_training_vector()` loop. The generator already inserts spaces between tokens, including punctuation. Once the fifteen seed sentences follow the same convention, I can replace the call inside `for s in sentences_list` with one line.

```python
v = d2v_model.infer_vector(s.split(), **inference_params)
```

For this passage, I split `s'inquiète` into `s' inquiète` in sentence 8. I use the four apostrophe forms that the comparison script found in the vocabulary, `t’`, `l’`, `n’` and `qu’`. I keep the space after each token. The original prompt also contained two tokens outside the Doc2Vec vocabulary, `comprenne` and `suffisament`. The latter is a misspelling of `suffisamment`. I leave the recorded trial as it ran.

I checked the one-line change on fifteen synthetic sentences with the same inference settings. The original loop returned a batch of shape `(1, 15, 500)`. All entries matched the comparison script’s stacking method exactly.

## 41. Do the replies use the same Doc2Vec settings as the context?

I pass `**inference_params` when I encode the 15 sentences. My corrected `select_next_phrase()` already calls `d2v_model.infer_vector(candidate_tokens)` on the words of the new line. Does leaving out the arguments change the result?

In the Gensim 4.4.0 code I tested, `infer_vector()` takes its defaults from the loaded model. I compared the two calls on 24 synthetic sentences with the same starting random state for each run. Both used 20 passes and a learning rate decreasing from 0.025 to 0.001. The largest absolute difference across all 12,000 coordinates was zero.

I can keep the selector as long as those defaults agree with the settings saved in notebook 2. This also keeps the one-argument call used in my generation tests. The selector still takes the **smallest cosine distance** to the prediction. That is the same choice as taking the largest cosine similarity in section 40.

To match the first trial I keep the spaces after `t’`, `l’`, `n’` and `qu’` in the seed. I also write `s' inquiète` as two tokens. After building `sentences_list`, I can check the settings and the input to the second BiLSTM before generating another word.

```python
defaults = {k: getattr(d2v_model, k) for k in inference_params}
assert defaults == inference_params, (defaults, inference_params)

V_val = generate_training_vector(sentences_list)
assert V_val.shape == (1, 15, 500) and np.isfinite(V_val).all()
print("OK", defaults, V_val.shape)
```

I tested this check with the synthetic model. It accepted the matching settings and caught a change from 20 to 25 passes.

### What needs to run in section 0?

When I returned to the original notebook, the check above stopped at `inference_params`. I had already defined `generate_training_vector()`, but Python only looks up that variable when I call the function. My check tried to use it even earlier.

I put the three loading cells from section 39 in the original notebook, in place of its old file loaders. The first finds the run directories, the second loads the vocabulary and models, and the third reads `inference_params` from `sentence_vectors.npz`. I keep that third cell even when I skip the longer validation check.

The original imports also included `spacy.load('fr')`. I can use `spacy.blank("fr")` for any remaining examples that tokenize raw French text, as in notebook 1. The generation loop already has token boundaries. I used the three loading cells in a fresh Python namespace with synthetic models and passed the resulting batch of shape `(1, 15, 500)` to the sentence predictor without loading spaCy.

## 42. What happens after the first reply?

I ran the rest of notebook 3 on the Mac. I asked for five sentences, with seven candidates per sentence, a limit of 80 tokens and a temperature of 0.201. The loop completed all five rounds. Here is what I got, with the spaces between tokens left in place.

```text
— je ne suis pas pas .
— je ne sais pas …
je ne sais pas …
— je ne sais pas …
je ne sais pas que tu veux , je ne vous sais pas , je ne sais pas …
```

I had picked “Je ne sais pas…” in section 40. By the end of this passage I had read those four words five times. The dash comes and goes, but the conversation stays in the same place.

The first line here was absent from the seven draws in section 40. The two runs had different candidates from the start. In this run I printed only the winning lines. I cannot tell how many times the word model proposed the same reply or what else the sentence model could have chosen.

### What choice did the selector have?

I can return to the moment just before the first repetition. To reconstruct that context I keep the last 13 sentences of the original passage and append the first two generated lines. I take the last 30 tokens for the word model. I use the same 15 sentence vectors for both trials.

I try the original temperature and 0.34, which I used in notebook 1. I start each set of seven draws with the same NumPy seed. These are fresh proposals. I cannot recover the discarded candidates from the printed passage.

```python
context_3 = sentences_list[2:] + text[:2]
_, seed_3 = create_seed(" ".join(context_3))
state = np.random.get_state(), d2v_model.random.get_state()
try:
    V_3 = generate_training_vector(context_3)

    for temp in (0.201, 0.34):
        np.random.seed(2018)
        d2v_model.random.seed(2018)
        options = define_phrases_candidates(
            seed_3.copy(), max_words=80, temperature=temp, nb_candidates_sents=7
        )
        chosen, _ = select_next_phrase(model_sequence, V_3, options)
        print(f"\nT = {temp}")
        for i, (line, _) in enumerate(options, 1):
            print(i, line.strip())
        print("Selected", chosen.strip())
finally:
    np.random.set_state(state[0])
    d2v_model.random.set_state(state[1])
```

If all seven proposals repeat the same words, changing the ranking rule alone cannot give me a different reply. If there are plausible alternatives, I can read what the selector passed over. More variety is useful only if it gives Nolan or Mara something worth saying.

### Did the word model leave me a choice?

I counted the four consecutive tokens `je ne sais pas` in each proposal. A dialogue dash before the phrase or punctuation after it makes no difference to this count. I counted every occurrence within a line and never joined two lines.

| Temperature | Counts in candidates 1 through 7 | Candidates with at least one match | Candidates with two or more | Total | Selected candidate |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.201 | 2, 1, 2, 4, 1, 5, 2 | 7/7 | 5/7 | 17 | 3 |
| 0.34 | 1, 0, 1, 0, 1, 1, 0 | 4/7 | 0/7 | 4 | 6 |

The candidates at 0.201 were longer overall. I also counted the possible positions for a four-token sequence within each line, including punctuation tokens. The phrase occupied 17 of 180 positions (9.44%) at 0.201 and 4 of 138 (2.90%) at 0.34.

All seven lines at 0.201 were different. Removing exact duplicates would have left me with exactly the same choices. Every line contained *je ne sais pas*. Candidate 2 said it once. The BiLSTM chose candidate 3.

> je ne sais pas , je ne sais pas …

At 0.34 the BiLSTM chose candidate 6, the short reply I had already seen as candidate 2 in the first set.

> je ne sais pas …

I read the three alternatives that avoided those four words. Candidate 2 stops at “je sais que tu as ?”. Candidates 4 and 7 lose their grammatical structure. I would have kept none of them.

For the first set, even a reader choosing by hand had to repeat the phrase or reject all seven candidates. For the second, I could avoid the phrase, but I still had no reply I liked. I would work on the quality of the proposals first. I have tried one context and one seed at each temperature. I cannot tell how often this happens in other passages.

<details>
<summary>All fourteen proposals in draw order</summary>

**Temperature 0.201**

```text
1. je ne suis pas , je ne suis pas , je ne suis pas que tu ne sais pas que tu as bien , je ne sais pas que tu as faire , je ne peux pas pas , je ne peux pas plus , je ne sais pas …
2. je ne sais pas …
3. je ne sais pas , je ne sais pas …
4. ce qu’ il est -ce que je ne sais pas que tu es , je ne peux pas que je ne suis pas , je ne sais pas que tu as , je ne suis pas , je ne sais pas que vous êtes , je ne sais pas …
5. je ne sais pas , je suis bien que tu n’ en pas la jeune fille , il faut la jeune fille .
6. je ne peux pas pas , je ne sais pas , je ne sais pas que tu veux , je ne sais pas que tu peux faire , je ne sais pas que tu ne sais pas , je ne sais pas …
7. je ne sais pas que le temps en fait , je ne sais pas que je ne suis pas .
```

**Temperature 0.34**

```text
1. c’ est ce que je ne suis pas pas que vous m’ êtes après un instant , mais je ne suis pas plus plus , je ne sais pas que je vais que vous ne vous fait pas de la cité .
2. je sais que tu as ?
3. — je ne sais pas , vous peux pas l’ on se trouve .
4. je n’ ai pas jamais à peine , — je ne suis pas , je crois que vous avez bien que vous le temps de la surface .
5. — je ne sais pas que tu peux pas , avez très bien , je ne peux pas pas , ajoute -t -il en direction de la vieille femme .
6. je ne sais pas …
7. j’ ai bien que la guerre , je ne peux pas que tu as , je ne suis pas même que les artistes que le jeune homme se tourne vers la jeune fille .
```

</details>

## Checking the changes

I want to know whether the saved notebook still works when I start a new session. In Jupyter, a function can keep working in memory even if I have changed or deleted the cell that defines it.

The tests read the saved code in notebook 3. They extract the functions needed for the checks, use fixed predictions and skip the cells that train or load the models. The checks cover two parts of the experiment.

| File | Tests | What I check |
| --- | ---: | --- |
| `test_cosine_ranking.py` | 5 | The closest candidate wins, ties keep the first candidate, and Doc2Vec receives the generated sentence. |
| `test_generation.py` | 8 | The example and defaults use 30 tokens, short seeds fail clearly, the loop respects punctuation and length limits, explicit lengths reach the predictor, and each run starts with the original list. |

Save the notebook and place both files in the `tests` directory. From the repository root, run the following command using the project's Python environment.

```sh
python -B -m unittest discover -s tests -v
```

All 13 tests should pass. They check the generation logic with controlled inputs. Running the trained models on the novel and judging their output are separate steps.

## Does the dialogue improve?

That question is still open. To separate the two effects, I want to compare these four cases on exactly the same candidates for each passage.

| Version | What Doc2Vec sees | Distance chosen |
| --- | --- | --- |
| Original | Rolling window | Largest |
| Ranking change only | Rolling window | Smallest |
| Encoding change only | Generated sentence | Largest |
| Both changes | Generated sentence | Smallest |

For each passage, keep the prompt, prediction and candidate pool fixed. Infer each representation once, then use the same distances for both ranking rules. Compare the selected lines without revealing which rule produced them. Does the reply answer the previous speaker? Can the reader still tell who is talking?

Sections 40 and 42 show how the corrected version reads in one exchange. I would need the four comparisons above to separate the effects of the two corrections.

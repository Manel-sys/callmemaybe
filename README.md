*This project has been created as part of the 42 curriculum by manferre.*

# call me maybe

## Description

**call me maybe** turns natural-language requests into **function calls**
that a program can execute. Given a list of available functions and a
prompt such as *"What is the sum of 2 and 3?"*, it does not answer the
question: it picks the right function and fills in its arguments with
the correct types.

```json
{
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2.0, "b": 3.0}
}
```

The model used is **Qwen/Qwen3-0.6B**, a small language model that is,
on its own, unreliable at producing structured output. The project's
goal is to make it reliable anyway, with **constrained decoding**: at
every generation step, every token that would break the JSON structure
or the function's schema is removed from the model's choices. The
model only ever chooses among valid tokens, so every output is valid
JSON that matches the function definitions, by construction.

Overview:

- Python 3.10+, with `pydantic` for every model, `numpy` for the masks,
  and the provided `llm_sdk` to run the model.
- Supported parameter types: `number`, `integer`, `string` and
  `boolean`.
- No step relies on the model producing correct JSON by itself: the
  JSON structure is written by the program, and every value is
  generated under a grammar.

## Instructions

### Requirements

- Python 3.10 or later
- [uv](https://docs.astral.sh/uv/) (installed automatically by
  `make install` if missing)
- Around 1.5 GB of disk space for the model files

### Installation

```bash
make install
```

This installs `uv` if needed and runs `uv sync`. On 42 machines, where
the home folder is small, the heavy files go to `/sgoinfre/$USER`:

- the virtual environment is created in `/sgoinfre/$USER/call_me_maybe`
  and linked to `.venv` in the project;
- the uv cache and Python installs go there too;
- the Hugging Face cache (`HF_HOME`) is pointed to
  `/sgoinfre/$USER/call_me_maybe/hf_cache` when the package is
  imported, unless `HF_HOME` is already set.

On any other machine, everything stays in the project folder and the
default caches.

### Running

```bash
uv run python -m src [--functions_definition <function_definition_file>] [--input <input_file>] [--output <output_file>]
```

All flags are optional, can be given in any order, and default to:

| Flag | Default |
|---|---|
| `--functions_definition` | `data/input/functions_definition.json` |
| `--input` | `data/input/function_calling_tests.json` |
| `--output` | `data/output/function_calls.json` |

The model is downloaded on the first run.

### Makefile rules

| Rule | What it does |
|---|---|
| `make install` | installs uv if needed and the dependencies |
| `make run` | runs the program; extra flags go in `ARGS` |
| `make debug` | runs the program under Python's debugger (`pdb`) |
| `make clean` | removes `__pycache__`, `.mypy_cache` and other caches |
| `make fclean` | `clean`, plus the virtual environment and the heavy files |
| `make lint` | `flake8 .` and `mypy` with the subject's flags |
| `make lint-strict` | `flake8 .` and `mypy --strict` |
| `make info` | shows the paths used for the environment and caches |

## Example usage

Run with the default files:

```bash
make run
```

Run with custom files:

```bash
make run ARGS="--functions_definition data/input/my_functions.json --input data/input/my_prompts.json --output out/calls.json"
# or, directly:
uv run python -m src --input data/input/my_prompts.json --output out/calls.json
```

For each prompt, a progress line is printed with the time, the number
of model calls and the result:

```
4.24s 4 calls fn_greet {'name': 'john'} <- Greet john
3.97s 3 calls fn_set_alarm {'enabled': True} <- Turn the alarm on
...
Total: 105.43s, 11/11 prompts generated
```

The output file holds one JSON array, with one object per prompt:

```json
[
    {
        "prompt": "Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS",
        "name": "fn_substitute_string_with_regex",
        "parameters": {
            "source_string": "Hello 34 I'm 233 years old",
            "regex": "\\d+",
            "replacement": "NUMBERS"
        }
    }
]
```

A function definitions file follows this format:

```json
[
    {
        "name": "fn_add_numbers",
        "description": "Add two numbers together and return their sum.",
        "parameters": {
            "a": {"type": "number"},
            "b": {"type": "number"}
        },
        "returns": {"type": "number"}
    }
]
```

and a prompts file this one:

```json
[
    {"prompt": "What is the sum of 2 and 3?"}
]
```

## Algorithm explanation

### Generation, step by step

A language model generates text one token at a time. At each step it
returns a score (a *logit*) for every token of its vocabulary, 151,936
for Qwen3, and normally the highest-scoring token is taken. Constrained
decoding changes one thing: before choosing, the score of every token
that would make the output invalid is set to `-inf`. The highest
remaining score is then always a valid token.

In this project, each step:

1. builds the set of allowed tokens from precomputed boolean masks;
2. if only one token is allowed, writes it **without running the
   model**;
3. otherwise runs the model once, keeps the logits of the allowed
   tokens, and takes the highest (greedy decoding, so results are
   deterministic).

### Vocabulary tables

At startup, `llm.py` decodes every token id on its own, to know exactly
what text each token adds to a sequence. It builds:

- `decoded_vocab`: token id → text;
- `allow_mask`: the usable tokens, excluding empty texts and fragments
  of multi-byte characters (texts containing `�`);
- `text_to_ids`: text → list of token ids.

### The grammar

`grammar.py` describes the JSON values as a state machine. Each state
says where we are in a value:

| Numbers | Strings |
|---|---|
| `NUMBER_START`, `NUMBER_AFTER_MINUS`, `NUMBER_LEADING_ZERO`, `NUMBER_INT_DIGITS`, `NUMBER_AFTER_DOT`, `NUMBER_FRAC_DIGITS` | `STRING_START`, `STRING_AFTER_SPACE`, `STRING_CONTENT`, `STRING_AFTER_BACKSLASH` |

`transition(state, char)` returns the next state, or `None` if the
character is not allowed. `transition_token` applies it character by
character, so one token can cross several states: ` "*` goes
`STRING_START → STRING_AFTER_SPACE → STRING_CONTENT → STRING_CONTENT`.

The grammar enforces JSON's rules: no leading zeros, at least one digit
after a dot, no unescaped quote or control character inside a string,
and only valid escapes after a backslash.

### The masks

All masks are built once, at startup, as numpy boolean arrays of the
size of the logits:

- **State masks**: for each state, the tokens that can continue the
  value from there. `STRING_CONTENT` allows 145,562 tokens;
  `NUMBER_INT_DIGITS` allows 11 (the ten digits and the dot).
- **End masks**: for each state and each ending, the tokens that can
  close the value. A token ends a value when it is made of valid
  content followed by exactly the ending, and the content part, read
  from that state, reaches a state where the value is complete. For
  strings, the endings are `",` and `"}`, and tokens like `)",` count:
  their content `)` is valid, and the quote after it closes the
  string. For numbers, the endings are `,` and `}`. A mask exists for
  every pair, even when it is empty: an empty end mask simply means the
  value cannot end yet (for example after `-` or `12.`).
- **No-dot mask**: the tokens without a dot, used for integers.

During generation, the allowed tokens are `state_mask | end_mask`:
continue, or end. Near the token limit, only the end mask is used, to
force the value to close.

### Choosing the function name

The name is generated with the **natural tokens** of the function
names (how the tokenizer itself splits them):

- while every remaining candidate continues with the same token, that
  token is written without running the model;
- at a **fork**, where candidates differ, the model chooses among their
  next tokens;
- once one candidate is left, the rest of its name is written directly.

So the number of model calls for a name equals the number of real
decisions. When a complete name is also the start of a longer one, the
closing quote is offered too, so the model can stop there.

### Generating the values

The JSON structure is written by the program as fixed text: the
closing quote of the name and `"parameters": {`, each key, the space
between parameters and the final braces. The model only generates the
values and their endings, with one generator per type:

| Type | How it is generated | Returned as |
|---|---|---|
| `number` | number grammar and end masks | `float` |
| `integer` | number grammar; if the model chooses a dot, the integer ends there | `int` |
| `string` | string grammar and end masks; the escapes are decoded with `json.loads` | `str` |
| `boolean` | one choice between the tokens ` true` and ` false` | `bool` |

Each value ends with a terminator chosen by the program, `,` if more
parameters follow and `}` after the last one, so the model can never
close the parameters too early.

### Two prompts

Each prompt is processed in two passes:

1. a **name prompt** lists every function and three examples, and ends
   with `{"name": "`;
2. a **value prompt** shows only the chosen function and the examples
   matching its parameter types, and ends right after the function
   name.

The model reruns the whole sequence on every call, so a shorter value
prompt makes every value step cheaper.

## Design decisions

- **Respect natural tokenization.** The point where the program's fixed
  text ends and the model's text starts must be a place where the
  tokenizer would split anyway. Qwen's tokenizer merges characters
  greedily (`",`, `)",`, ` "*`, ` true` are all single tokens), and in
  its training data the model never saw these merges split. Forcing a
  split puts it in situations it does not know and degrades its
  choices. So:
  - string and boolean keys end right after the colon (`"regex":`) and
    the model writes the space itself, with its merged first token;
  - number and integer keys include the space (`"a": `), since digits
    never merge with it;
  - the value prompt ends before the closing quote of the name, so
    `",` stays one token.
- **The model writes its own endings.** A string ends with a token
  like `)",` rather than a standalone `",`, so the model can close the
  value with the token it would naturally use.
- **Few-shot examples by type.** The examples are invented functions,
  never the ones from the input files. The value prompt only shows the
  examples whose values share a type with the chosen function (integer
  parameters use the number examples, since both are written as plain
  digits). Examples teach the *format*; correctness of the format is
  guaranteed by the masks.
- **Whole-number examples.** An example with `16.0` made the model
  write `.0` everywhere; examples with plain integers fixed it.
- **Integers ending at the dot.** When the model wants a fractional
  part for an integer, the integer ends before the dot (`2.5` → `2`)
  instead of letting the model continue with other digits.
- **One builder for all end masks.** Numbers and strings use the same
  method, with their own states, endings and accepted final states.
  This also makes the masks independent of the tokenizer: one that
  merges digits with commas would work without changes.
- **Errors never crash the program.** The input files are validated
  with pydantic. A function whose only problem is an unsupported
  parameter type is skipped with a warning, and so is an invalid
  prompt. A prompt whose generation fails is skipped with a message.
  Any other error is printed as one line on stderr, with exit code 1.
- **Return types are not checked against the supported types.**
  Return values are never generated, so a function returning, say,
  an array can still be called.
- **Heavy files outside the home folder on 42 machines,** so the
  project installs within the disk quota.

## Performance analysis

Measured on a Lenovo Legion 5 laptop, CPU only.

### Accuracy

On the provided test file, **11 out of 11** calls are correct: every
function name and every argument value.

| Prompt | Result |
|---|---|
| What is the sum of 2 and 3? | `fn_add_numbers {a: 2.0, b: 3.0}` |
| Greet shrek | `fn_greet {name: "shrek"}` |
| Calculate the square root of 144 | `fn_get_square_root {a: 144.0}` |
| Replace all numbers in "Hello 34 I'm 233 years old" with NUMBERS | regex `\d+` |
| Replace all vowels in 'Programming is fun' with asterisks | regex `([aeiouAEIOU])`, replacement `*` |
| Substitute the word 'cat' with 'dog' in ... | regex `cat`, replacement `dog` |

On an extended file of 23 prompts (decimals, booleans, integers and
mixed types), 22 match the expected answer. The miss is
*"Move back 4 steps"*, where the model writes `4` instead of `-4` (see
the limitations).

### Speed

- **105 to 113 seconds** for the 11 provided prompts, across runs on
  the same machine, well within the 5-minute limit. The variation
  comes from the machine's load, not from the code: the call counts
  are identical between runs.
- **About 190 seconds** for the 23 prompts of the extended file.
- Building the state masks takes about 0.6 seconds.

The cost of a prompt depends on its number of **model calls**, since
every forced token is free:

| Prompt | Model calls |
|---|---|
| Turn the alarm on (boolean) | 3 |
| Greet john | 4 |
| What is the sum of 265 and 345? | 9 |
| Replace all numbers in "Hello 34 I'm 233 years old" ... | 22 |

String arguments are the most expensive, since every token of the text
is a decision.

### Reliability

- **Valid JSON: 100%.** The output file is written with `json.dump`
  from validated pydantic objects, and every value comes from a
  grammar, so it always parses and always matches the definitions.
- **Deterministic:** greedy decoding gives the same output on every
  run.
- **Never crashes:** invalid inputs, unsupported types and generation
  failures are reported with a clear message.

## Challenges faced

The table shows how accuracy and time evolved on the 11 provided
prompts.

| Step | Correct calls | Time | What changed |
|---|---|---|---|
| Baseline | 9/11 (11/11 names) | ~158 s | the two regex prompts had wrong values |
| Seven prompt experiments | no improvement | — | wording and instructions could not fix the regexes |
| Free-generation diagnostic | — | — | without constraints, the model wrote the correct regexes |
| Fix 1: merged string endings | 10/11 | 137.8 s | `([0-9]+)` became correct |
| Fix 2: model writes the opening quote | `\d+` and `*` correct | 155.7 s | the vowels regex became `\w+\|aeiou` |
| Fix 2 + examples by type (11 examples, up to 7 per prompt) | 11/11 | 137.5 s | vowels regex `[aeiou]`, lowercase only |
| An extra regex-style example | no change | +25 s | reverted |
| 6 format-only examples | 11/11 | 112.6 s | vowels regex `([aeiouAEIOU])` |
| One builder for all end masks | 11/11 | 105.4 s | same results and call counts |

The main difficulties:

- **Wrong regex values.** No prompt wording helped. A diagnostic that
  let the model generate freely showed it *could* write the right
  values, so the problem was the constraints, not the model. Comparing
  token by token showed the cause: merged tokens at the string
  boundaries (`)",`, ` "*`, ` "\\`) that the constraints forbade. Fix 1
  allowed endings with content (`)",`), and fix 2 let the model write
  the space and the opening quote itself.
- **Fewer examples, better answers.** An example about uppercase
  letters had nudged the model to a lowercase-only vowels regex. With
  format-only examples, the model fell back on its training, where
  `[aeiouAEIOU]` is the common form, and the prompts got shorter and
  faster.
- **An endless number.** The square root of 144 came out as
  `144.000…` until the token limit. An example with a plain integer
  answer (`fn_cube`, 27) fixed it, while an example with `16.0` made
  every number end in `.0`.
- **Forcing text inside a name.** Writing `fn_` as fixed text split
  the function names differently from the tokenizer, and *"Greet
  shrek"* went to `fn_get_square_root`. Forcing only natural tokens,
  and remembering which candidates the chosen token belongs to, fixed
  the choice and removed an extra model call.
- **An integer prompt with a decimal.** For *"Wait 2.5 seconds"* with
  an integer parameter, blocking the dot made the model continue with
  `5` and zeros, giving `2500000000`. Treating the dot as the end of
  the integer gives `2`, in 3 model calls instead of 11.
- **A missing state.** A typo left `NUMBER_AFTER_DOT` out of the
  number states, which would have crashed the first decimal number.
  The provided tests only use integers; a decimal test found it.
- **42 machines.** The model and the virtual environment did not fit
  in the home folder; they are stored in sgoinfre.

## Testing strategy

- **Provided tests.** The full test file, run after every change, and
  compared with the previous run on both the values and the number of
  model calls. Identical call counts show that a refactoring did not
  change the decoding.
- **Custom definition files** for each type and transition:
  - decimals (`What is 2.5 + 3?`);
  - booleans: both values, a boolean after a string, after a number,
    and negations (*"without muting"*);
  - integers: small, multi-digit, negative, a decimal given for an
    integer, and a number and an integer in the same function;
  - a prompt that matches no function.
- **Error handling.** Each case must print one line on stderr, with no
  traceback:
  - missing file, invalid JSON, a top-level value that is not a list;
  - empty lists, blank prompts and names, unknown keys;
  - unsupported parameter types (the function is skipped with a
    warning), duplicate function names;
  - unknown flags, a flag given twice, a flag without a path;
  - an output path that is a directory.
- **Diagnostics** in `tests/`, run from the project root:
  - `uv run python -m tests.free_generation` lets the model generate
    without constraints, to tell model errors from decoding errors;
  - `uv run python -m tests.check_unicode` checks that non-ASCII words
    can be built from the vocabulary.
- **Unit checks with a fake vocabulary** for the mask builders and the
  generators, with scripted token choices, to test edge cases the real
  model rarely reaches.
- **Static checks:** `make lint` and `make lint-strict`.

## Known limitations

- A prompt that matches no function still gets one: the masks only
  allow defined names. *"What is the weather in Lisbon?"* gave
  `fn_get_square_root` with an invented number.
- The model does not always turn words into signs: *"Move back 4
  steps"* gives `4`, not `-4`.
- Numbers and integers are limited to 12 tokens (one digit per token),
  and strings to 64 tokens.
- An integer given a decimal value is truncated at the dot, not
  rounded.
- `\uXXXX` escapes are not accepted in strings; the model writes the
  characters directly instead.
- Tokens merged after a value's ending, such as `"}}` or `}}`, are not
  used: the last value ends with `"}` or `}` and the program adds the
  final brace.
- Supported types are `number`, `integer`, `string` and `boolean`.
  Functions with other parameter types (arrays, objects, null) are
  skipped with a warning.

## Resources

- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B):
  the model, its chat format and the thinking block.
- [Hugging Face: summary of the tokenizers](https://huggingface.co/docs/transformers/tokenizer_summary):
  how byte-level BPE splits text into tokens.
- Sennrich, Haddow and Birch, [*Neural Machine Translation of Rare
  Words with Subword Units*](https://arxiv.org/abs/1508.07909) (2016):
  the BPE algorithm.
- Willard and Louf, [*Efficient Guided Generation for Large Language
  Models*](https://arxiv.org/abs/2307.09702) (2023): constrained
  decoding with state machines over the vocabulary, the idea behind
  the masks.
- [Outlines](https://github.com/dottxt-ai/outlines): a library for
  structured generation with the same approach.
- Brown et al., [*Language Models are Few-Shot
  Learners*](https://arxiv.org/abs/2005.14165) (2020): few-shot
  prompting.
- [RFC 8259](https://www.rfc-editor.org/rfc/rfc8259): the JSON format,
  for the number and string grammars.
- [Understanding JSON Schema](https://json-schema.org/understanding-json-schema/):
  the type names used in the function definitions.
- [Pydantic documentation](https://docs.pydantic.dev/),
  [NumPy documentation](https://numpy.org/doc/) and
  [uv documentation](https://docs.astral.sh/uv/).

### How AI was used

Claude (Anthropic) was used throughout the project as a tutor and a
reviewer:

- **Explanations:** constrained decoding, BPE tokenization, logits and
  masks, numpy operations, pydantic validation, Python details such as
  generator expressions and module imports.
- **Code review:** reviewing my code at each step and pointing out
  bugs, for example a stale mask in the number generator, an
  off-by-one in the name generation, an in-place change to a shared
  mask, and the missing `NUMBER_AFTER_DOT` state.
- **Diagnosis:** the free-generation diagnostic and the token-by-token
  comparison that led to fix 1 and fix 2.
- **Code, when I asked for it:** the sgoinfre setup of the Makefile,
  parts of the parser, the shared end-mask builder, the
  integer-ends-at-the-dot rule, merging two versions of the prompt
  code, the test definition files, and the docstrings.
- **This README,** drafted from the project's measurements and then
  reviewed.

Every suggestion was tested on the real model and kept only when the
results confirmed it.

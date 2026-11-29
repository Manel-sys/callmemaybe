"""Constrained decoding: turn model logits into a valid function call.

At each step, the decoder builds the set of tokens that keep the value
valid, and lets the model choose only among them. The masks used for
this are built once, from the vocabulary and the grammar.
"""

import json
from typing import Any
import numpy as np
import numpy.typing as npt
from .grammar import Grammar, State
from .llm import Qwen3LLM
from .validation_models import FunctionDefinition, ParamTypes


class DecoderError(Exception):
    """Raised when the decoder cannot produce a valid value."""
    pass


class Decoder:
    """Generate function names and argument values token by token.

    Every token the model may pick is restricted by a mask, so the
    generated text always follows the expected JSON structure.

    Attributes:
        MAX_NUMBER_TOKENS: the most tokens a number or integer may use.
        MAX_STRING_TOKENS: the most tokens a string may use.
        NAME_EXAMPLES: how many examples the name prompt shows.
        example_calls: the few-shot examples, as (request, function
            name, parameters). The functions are invented, not the
            ones from the input files.
        model: the model to generate with.
        state_masks: for each grammar state, the tokens that may come
            next as content.
        number_end_masks: for each number state and terminator, the
            tokens that end the number.
        string_end_masks: for each string state and ending ('",' or
            '"}'), the tokens that end the string.
        no_dot_mask: the allowed tokens that contain no dot.
        model_calls: how many times the model has been run.
    """

    MAX_NUMBER_TOKENS: int = 12
    MAX_STRING_TOKENS: int = 64

    NAME_EXAMPLES: int = 3

    example_calls: tuple[tuple[str, str, dict[str, Any]], ...] = (
        ("What is 7 times -3?",
         "fn_multiply", {"x": 7, "y": -3}),
        ("Calculate the cube of 27",
         "fn_cube", {"n": 27}),
        ("Translate 'good morning' into French",
         "fn_translate", {"text": "good morning", "language": "French"}),
        ("Turn off the kitchen lights",
         "fn_set_light", {"room": "kitchen", "on": False}),
        ("Count the words in ''",
         "fn_count_words", {"text": ""}),
        (r"Open the file C:\Users\ana\notes.txt",
         "fn_open_file", {"path": r"C:\Users\ana\notes.txt"}),
        ("Enable dark mode",
         "fn_set_dark_mode", {"enabled": True}),
    )

    def __init__(self, model: Qwen3LLM) -> None:
        """Store the model and build the masks used during generation.

        Args:
            model: the loaded model, with its vocabulary tables.

        Raises:
            DecoderError: if the vocabulary has no token that can end
                a number or a string with one of the endings.
        """
        self.model: Qwen3LLM = model
        self.state_masks: dict[State, npt.NDArray[np.bool_]] = (
            self._build_state_masks())
        self.number_end_masks: dict[tuple[State, str],
                                    npt.NDArray[np.bool_]] = (
            self._build_end_masks(Grammar.NUMBER_STATES,
                                  Grammar.NUMBER_ENDS,
                                  Grammar.NUMBER_END_STATES))
        self.string_end_masks: dict[tuple[State, str],
                                    npt.NDArray[np.bool_]] = (
            self._build_end_masks(Grammar.STRING_STATES,
                                  Grammar.STRING_ENDS,
                                  Grammar.STRING_END_STATES))
        self.no_dot_mask: npt.NDArray[np.bool_] = (
            self._build_no_dot_mask()
        )
        self.model_calls: int = 0

    def _build_state_masks(self) -> dict[State, npt.NDArray[np.bool_]]:
        """Return, for each grammar state, the tokens that may follow it.

        A token is allowed in a state when every one of its characters
        is valid there, read with Grammar.transition_token.

        Returns:
            A boolean mask of size logits_size for each state, limited
            to the model's allowed tokens.
        """
        state_masks: dict[State, npt.NDArray[np.bool_]] = {}
        for state in State:
            mask: npt.NDArray[np.bool_] = np.zeros(self.model.logits_size,
                                                   dtype=bool)
            for token_id, token_text in self.model.decoded_vocab.items():
                if Grammar.transition_token(state, token_text) is not None:
                    mask[token_id] = True

            mask &= self.model.allow_mask
            state_masks[state] = mask

        return state_masks

    def _build_end_masks(self, states: tuple[State, ...],
                         ends: tuple[str, ...], end_states: set[State]
                         ) -> dict[tuple[State, str], npt.NDArray[np.bool_]]:
        """Return, per state and end text, the tokens that end a value.

        A token ends a value when its text is valid content followed by
        exactly the end text, for example ')",' for a string or ',' for
        a number. The content part, read from the state, must reach one
        of end_states: a complete number, or string content where the
        next quote closes the string. A token that is exactly the end
        text is the case of empty content. A mask is built for every
        pair, even when no token ends the value from that state.

        Args:
            states: the states the value can be in.
            ends: the end texts to look for.
            end_states: the states the content part must reach.

        Returns:
            A boolean mask of size logits_size for each (state, end)
            pair, limited to the model's allowed tokens.

        Raises:
            DecoderError: if no token ends a value with one of the end
                texts, from any of the states.
        """
        masks: dict[tuple[State, str], npt.NDArray[np.bool_]] = {
            (state, end): np.zeros(self.model.logits_size, dtype=bool)
            for state in states for end in ends
        }

        for token_id, token_text in self.model.decoded_vocab.items():
            for end in ends:
                if not token_text.endswith(end):
                    continue
                content: str = token_text[:-len(end)]
                for state in states:
                    if Grammar.transition_token(state, content) in end_states:
                        masks[(state, end)][token_id] = True

        for mask in masks.values():
            mask &= self.model.allow_mask

        for end in ends:
            if not any(masks[(state, end)].any() for state in states):
                raise DecoderError(
                    "No token in the vocabulary can end a value with "
                    f"'{end}'."
                )

        return masks

    def _build_no_dot_mask(self) -> npt.NDArray[np.bool_]:
        """Return the mask of the allowed tokens that contain no dot.

        gen_integer uses it to keep a dot out of the tokens that end
        an integer.

        Returns:
            A boolean mask of size logits_size.
        """
        mask: npt.NDArray[np.bool_] = np.zeros(
            self.model.logits_size, dtype=bool)

        for token_id, token_text in self.model.decoded_vocab.items():
            if "." not in token_text:
                mask[token_id] = True

        mask &= self.model.allow_mask

        return mask

    @staticmethod
    def format_call(name: str, parameters: dict[str, Any]) -> str:
        """Return a function call as one line of JSON.

        Args:
            name: the function name.
            parameters: the arguments, as Python values.

        Returns:
            The call as JSON, in the same format as the generated
            answer. Non-ASCII characters are kept as they are.
        """
        return json.dumps({"name": name, "parameters": parameters},
                          ensure_ascii=False)

    @staticmethod
    def format_function(func: FunctionDefinition) -> str:
        """Return one function as a line for the prompt.

        Args:
            func: the function definition.

        Returns:
            A line like '- fn_name(a: number, b: string): description'.
        """
        params: str = ", ".join(
            f"{param_name}: {param_def.type.value}"
            for param_name, param_def in func.parameters.items()
        )
        return f"- {func.name}({params}): {func.description}"

    @staticmethod
    def _value_type(value: Any) -> ParamTypes | None:
        """Return the parameter type of an example value.

        bool is checked first, because in Python True is also an int.
        Every int or float counts as NUMBER.

        Args:
            value: a parameter value from an example.

        Returns:
            The matching type, or None if the value has none.
        """
        if isinstance(value, bool):
            return ParamTypes.BOOLEAN
        if isinstance(value, (int, float)):
            return ParamTypes.NUMBER
        if isinstance(value, str):
            return ParamTypes.STRING
        return None

    def _format_examples(
            self, examples: list[tuple[str, str, dict[str, Any]]]) -> str:
        """Return the given few-shot examples as Request/Answer lines.

        Args:
            examples: the examples to show, as (request, function name,
                parameters).

        Returns:
            Two lines per example, 'Request: ...' and 'Answer: ...'.
        """
        return "\n".join(
            f"Request: {request}\nAnswer: {self.format_call(name, params)}"
            for request, name, params in examples
        )

    def _examples_for(self, func_def: FunctionDefinition
                      ) -> list[tuple[str, str, dict[str, Any]]]:
        """Return the examples that show the function's parameter types.

        An example is kept when at least one of its values has a type
        the function also uses. Integer parameters are matched with
        number examples, since both are written as plain digits. A
        function with no parameters (or no matching example) gets the
        first few examples, so the prompt still shows the answer format.

        Args:
            func_def: the chosen function.

        Returns:
            The selected examples, in their original order.
        """
        wanted: set[ParamTypes] = set()
        for param in func_def.parameters.values():
            if param.type == ParamTypes.INTEGER:
                wanted.add(ParamTypes.NUMBER)
            else:
                wanted.add(param.type)

        selected: list[tuple[str, str, dict[str, Any]]] = []
        for example in self.example_calls:
            example_types: set[ParamTypes | None] = set()
            for value in example[2].values():
                example_types.add(self._value_type(value))
            if wanted & example_types:
                selected.append(example)

        if selected:
            return selected
        return list(self.example_calls[:self.NAME_EXAMPLES])

    @staticmethod
    def _chat(system: str, prompt: str, answer_start: str) -> str:
        """Wrap system text and a request in Qwen's chat format.

        The thinking block is left empty, so the model answers
        directly. The text ends with the beginning of the assistant's
        answer, so the model continues from there.

        Args:
            system: the instructions, functions and examples.
            prompt: the user's request.
            answer_start: the start of the answer, already written.

        Returns:
            The full prompt text.
        """
        return (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            f"{answer_start}"
        )

    def build_name_prompt(self, prompt: str,
                          func_defs: list[FunctionDefinition]) -> str:
        """Return the prompt used to choose the function.

        It lists every available function and the first NAME_EXAMPLES
        examples, and ends where the function name starts.

        Args:
            prompt: the user's request.
            func_defs: the available functions.

        Returns:
            The prompt text, ending with '{"name": "'.
        """
        functions: str = "\n".join(self.format_function(f) for f in func_defs)
        examples: str = self._format_examples(
            list(self.example_calls[:self.NAME_EXAMPLES]))
        system: str = (
            "You translate a user request into a single function call.\n"
            "Pick the one function that matches the request.\n"
            "Answer only with JSON in this format:\n"
            '{"name": "<function name>", "parameters": {...}}\n'
            "\n"
            f"Available functions:\n{functions}\n"
            "\n"
            "Examples (these example functions are not available):\n"
            f"{examples}"
        )
        return self._chat(system, prompt, '{"name": "')

    def build_value_prompt(self, prompt: str,
                           func_def: FunctionDefinition) -> str:
        """Return the prompt used to generate the arguments.

        It shows only the chosen function and the examples that match
        its parameter types, which keeps it shorter than the name
        prompt. It ends right after the function name, without the
        closing quote: the parameters start with '",', which is one
        natural token.

        Args:
            prompt: the user's request.
            func_def: the chosen function.

        Returns:
            The prompt text, ending with '{"name": "<function name>'.
        """
        system: str = (
            "You fill in the arguments of a function call for a user "
            "request.\n"
            "Copy text arguments exactly as they appear in the request. "
            "An empty quoted text ('' or \"\") is an empty string.\n"
            "Answer only with JSON in this format:\n"
            '{"name": "<function name>", "parameters": {...}}\n'
            "\n"
            f"Function:\n{self.format_function(func_def)}\n"
            "\n"
            "Examples (these example functions are not available):\n"
            f"{self._format_examples(self._examples_for(func_def))}"
        )
        return self._chat(system, prompt, '{"name": "' + func_def.name)

    def _pick(self, sequence: list[int], allowed: set[int]) -> int:
        """Return the allowed token with the highest score.

        With a single allowed token, it is returned without running the
        model. Otherwise the model is run once, every other token's
        logit is set to -inf, and the highest one is taken. The token
        is not added to the sequence.

        Args:
            sequence: the token ids so far.
            allowed: the ids the model may choose from.

        Returns:
            The chosen token id.

        Raises:
            DecoderError: if allowed is empty.
            LLMError: if the model fails while running.
        """
        if not allowed:
            raise DecoderError("No possible solution found.")
        if len(allowed) == 1:
            return next(iter(allowed))

        mask: npt.NDArray[np.bool_] = np.zeros(
            self.model.logits_size, dtype=bool)
        mask[list(allowed)] = True
        logits: npt.NDArray[np.float32] = (
            self.model.get_logits_from_input_ids(sequence))
        self.model_calls += 1
        masked: npt.NDArray[np.float32] = np.where(mask, logits, -np.inf)
        return int(np.argmax(masked))

    def _next_token_position(self, name_ids: list[int],
                             generated: str) -> int | None:
        """Find where a name's natural tokens continue after a prefix.

        Args:
            name_ids: the natural token ids of a function name.
            generated: the part of the name written so far.

        Returns:
            The position in name_ids of the next token, if the tokens
            before it spell exactly generated. None if generated ends
            in the middle of one of the name's tokens, or covers the
            whole name.
        """
        text: str = ""
        for position, token_id in enumerate(name_ids):
            if text == generated:
                return position
            text += self.model.decoded_vocab[token_id]
            if len(text) > len(generated):
                return None
        return None

    def gen_func_name(self, sequence: list[int],
                      names: list[str]) -> str:
        """Generate the name of one of the available functions.

        The name is written with its natural tokens. When every
        remaining candidate continues with the same token, that token
        is written without running the model; the model is only run at
        forks, where the candidates differ. Once a single candidate is
        left, the rest of it is written directly. When a complete name
        is also the start of a longer one, the model may choose the
        closing quote to stop there. The quote is never added to the
        sequence.

        Args:
            sequence: the token ids of the name prompt, ending with
                '{"name": "'. The name's tokens are added to it in
                place.
            names: the names of the available functions.

        Returns:
            The chosen function name.

        Raises:
            DecoderError: if no candidate is left, no token is allowed
                at a fork, or the name does not finish within the step
                limit.
            LLMError: if the model fails while running or a name cannot
                be encoded.
        """
        func_name_ids: dict[str, list[int]] = {
            name: self.model.encode(name) for name in names}
        generated: str = ""
        committed: set[str] | None = None
        max_steps: int = max(len(name) for name in names) + 1

        for _ in range(max_steps):
            candidates: list[str] = [
                name for name in names
                if name.startswith(generated)
                and (committed is None or name in committed)]
            if not candidates:
                raise DecoderError(
                    f"No function name starts with '{generated}'.")

            complete: bool = generated in names
            if complete and len(candidates) == 1:
                return generated
            elif len(candidates) == 1:
                name: str = candidates[0]
                position: int | None = self._next_token_position(
                    func_name_ids[name], generated)
                if position is not None:
                    rest_ids: list[int] = func_name_ids[name][position:]
                else:
                    rest_ids = self.model.encode(name[len(generated):])
                sequence.extend(rest_ids)
                return name

            next_ids: list[int | None] = []
            for name in candidates:
                pos: int | None = self._next_token_position(
                    func_name_ids[name], generated)
                next_ids.append(None if pos is None
                                else func_name_ids[name][pos])

            first: int | None = next_ids[0]
            if (not complete and first is not None
                    and all(i == first for i in next_ids)):
                sequence.append(first)
                generated += self.model.decoded_vocab[first]
                continue

            allowed: set[int] = set()
            for name, next_id in zip(candidates, next_ids):
                if next_id is not None:
                    allowed.add(next_id)
                    continue
                rest: str = name[len(generated):]
                for k in range(1, len(rest) + 1):
                    allowed.update(self.model.text_to_ids.get(rest[:k], []))
            if complete:
                allowed.update(self.model.text_to_ids.get('"', []))

            token_id: int = self._pick(sequence, allowed)
            token: str = self.model.decoded_vocab[token_id]
            if token == '"':
                return generated

            chosen: set[str] = {
                name for name, next_id in zip(candidates, next_ids)
                if next_id == token_id}
            if chosen:
                committed = chosen

            sequence.append(token_id)
            generated += token

        raise DecoderError("Function name generation did not finish.")

    def gen_number(self, sequence: list[int], terminator: str) -> float:
        """Generate a JSON number, then the given terminator.

        The model chooses the number one token at a time, constrained by
        the number grammar. It ends the number with a token made of
        optional digits and the terminator (',' or '}'), which stays in
        the sequence. Near the length limit, the end is forced as soon
        as the number can end.

        Args:
            sequence: the token ids so far, ending with the key and its
                space. The number and the terminator are added to it in
                place.
            terminator: ',' if more parameters follow, '}' after the
                last one.

        Returns:
            The number, always as a float.

        Raises:
            DecoderError: if a chosen token breaks the grammar, no
                token is allowed, or the number does not end within
                MAX_NUMBER_TOKENS tokens.
            LLMError: if the model fails while running.
        """
        state: State = State.NUMBER_START
        generated: str = ""

        for step in range(self.MAX_NUMBER_TOKENS):
            steps_left: int = self.MAX_NUMBER_TOKENS - step
            end_mask: npt.NDArray[np.bool_] = (
                self.number_end_masks[(state, terminator)])

            if steps_left <= 2 and end_mask.any():
                mask: npt.NDArray[np.bool_] = end_mask
            else:
                mask = self.state_masks[state] | end_mask

            allowed: set[int] = set(np.flatnonzero(mask).tolist())
            token_id: int = self._pick(sequence, allowed)
            sequence.append(token_id)
            token_text: str = self.model.decoded_vocab[token_id]

            if end_mask[token_id]:
                generated += token_text[:-len(terminator)]
                return float(generated)

            next_state: State | None = Grammar.transition_token(state,
                                                                token_text)
            if next_state is None:
                raise DecoderError(f"Invalid token '{token_text}' after "
                                   f"number '{generated}'.")

            generated += token_text
            state = next_state

        raise DecoderError(
            f"Number generation did not finish: '{generated}'.")

    def gen_integer(self, sequence: list[int], terminator: str) -> int:
        """Generate a JSON integer, then the given terminator.

        Works like gen_number, with one difference: when the model picks
        a token with a dot, it wants a fractional part, which an integer
        cannot have. The integer then ends before the dot: the digits
        are kept, the dot is dropped and the terminator is written, so
        2.5 becomes 2. Ending tokens never contain a dot.

        Args:
            sequence: the token ids so far, ending with the key and its
                space. The integer and the terminator are added to it
                in place.
            terminator: ',' if more parameters follow, '}' after the
                last one.

        Returns:
            The integer.

        Raises:
            DecoderError: if a chosen token breaks the grammar, no
                token is allowed, or the integer does not end within
                MAX_NUMBER_TOKENS tokens.
            LLMError: if the model fails while running or the
                terminator cannot be encoded.
        """
        state: State = State.NUMBER_START
        generated: str = ""

        for step in range(self.MAX_NUMBER_TOKENS):
            steps_left: int = self.MAX_NUMBER_TOKENS - step
            end_mask: npt.NDArray[np.bool_] = (
                self.number_end_masks[(state, terminator)] & self.no_dot_mask)

            if steps_left <= 2 and end_mask.any():
                mask: npt.NDArray[np.bool_] = end_mask
            else:
                mask = self.state_masks[state] | end_mask

            allowed: set[int] = set(np.flatnonzero(mask).tolist())
            token_id: int = self._pick(sequence, allowed)
            token_text: str = self.model.decoded_vocab[token_id]

            if "." in token_text:
                kept: str = token_text[:token_text.index(".")]
                generated += kept
                sequence.extend(self.model.encode(kept + terminator))
                return int(generated)

            sequence.append(token_id)

            if end_mask[token_id]:
                generated += token_text[:-len(terminator)]
                return int(generated)

            next_state: State | None = Grammar.transition_token(state,
                                                                token_text)
            if next_state is None:
                raise DecoderError(f"Invalid token '{token_text}' after "
                                   f"integer '{generated}'.")

            generated += token_text
            state = next_state

        raise DecoderError(
            f"Integer generation did not finish: '{generated}'.")

    def gen_string(self, sequence: list[int], terminator: str) -> str:
        """Generate a JSON string value, then its closing terminator.

        The sequence ends with the key and its colon. The model writes
        the opening quote itself, so it can use its natural first token
        (for example ' "' or ' "*'). It then writes the content, and ends
        the string with a token made of optional content, the closing
        quote and the terminator (for example '",' or ')",'), which stays
        in the sequence. Near the length limit, the end is forced as soon
        as the current state allows it. The JSON escapes are decoded in
        the returned value.

        Args:
            sequence: the token ids so far, ending with the key and its
                colon. The string and its ending are added to it in
                place.
            terminator: ',' if more parameters follow, '}' after the
                last one.

        Returns:
            The string value, with its escapes decoded (the JSON text
            '\\\\d+' becomes the value '\\d+').

        Raises:
            DecoderError: if a chosen token breaks the grammar, no
                token is allowed, or the string does not end within
                MAX_STRING_TOKENS tokens.
            LLMError: if the model fails while running.
        """
        state: State = State.STRING_START
        generated: str = ""
        end_text: str = '"' + terminator

        for step in range(self.MAX_STRING_TOKENS):
            steps_left: int = self.MAX_STRING_TOKENS - step
            end_mask: npt.NDArray[np.bool_] = (
                self.string_end_masks[(state, end_text)])

            if steps_left <= 2 and end_mask.any():
                mask: npt.NDArray[np.bool_] = end_mask
            else:
                mask = self.state_masks[state] | end_mask

            allowed: set[int] = set(np.flatnonzero(mask).tolist())
            token_id: int = self._pick(sequence, allowed)
            sequence.append(token_id)
            token_text: str = self.model.decoded_vocab[token_id]

            if end_mask[token_id]:
                generated += token_text[:-len(end_text)]
                content: str = generated[generated.index('"') + 1:]
                value: str = json.loads('"' + content + '"')
                return value

            next_state: State | None = Grammar.transition_token(state,
                                                                token_text)
            if next_state is None:
                raise DecoderError(f"Invalid token '{token_text}' inside "
                                   f"string '{generated}'.")

            generated += token_text
            state = next_state

        raise DecoderError(
            f"String generation did not finish: '{generated}'.")

    def gen_boolean(self, sequence: list[int], terminator: str) -> bool:
        """Generate a JSON boolean, then the given terminator.

        The model chooses between the first tokens of ' true' and
        ' false', with the space, since that is how the words follow a
        colon in natural JSON. This is the only decision, so it takes
        one model call. The rest of the chosen word, if it has more
        tokens, and the terminator are then written directly.

        Args:
            sequence: the token ids so far, ending with the key and its
                colon. The word and the terminator are added to it in
                place.
            terminator: ',' if more parameters follow, '}' after the
                last one.

        Returns:
            True or False.

        Raises:
            DecoderError: if ' true' and ' false' start with the same
                token, or the chosen token matches neither word.
            LLMError: if the model fails while running or a text
                cannot be encoded.
        """
        generated: str = ""

        bool_ids: dict[bool, list[int]] = {
            True: self.model.encode(" true"),
            False: self.model.encode(" false"),
            }

        first_ids: dict[bool, int] = {
            True: bool_ids[True][0],
            False: bool_ids[False][0],
            }

        if first_ids[True] == first_ids[False]:
            raise DecoderError("true and false start with the same token")

        allowed: set[int] = set(first_ids.values())
        token_id: int = self._pick(sequence, allowed)
        sequence.append(token_id)
        generated += self.model.decoded_vocab[token_id]

        chosen: bool | None = None
        for key, value in first_ids.items():
            if chosen is None:
                chosen = key if value == token_id else None

        if chosen is not None:
            sequence.extend(bool_ids[chosen][1:])
            sequence.extend(self.model.encode(terminator))
        else:
            raise DecoderError(f"Boolean generation did not finish:"
                               f" '{generated}'.")

        return chosen

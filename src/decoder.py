import json
from typing import Any
import numpy as np
import numpy.typing as npt
from .grammar import Grammar, State
from .llm import Qwen3LLM
from .validation_models import FunctionDefinition, ParamTypes


class DecoderError(Exception):
    pass


class Decoder:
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
        mask: npt.NDArray[np.bool_] = np.zeros(
            self.model.logits_size, dtype=bool)

        for token_id, token_text in self.model.decoded_vocab.items():
            if "." not in token_text:
                mask[token_id] = True

        mask &= self.model.allow_mask

        return mask

    @staticmethod
    def format_call(name: str, parameters: dict[str, Any]) -> str:
        return json.dumps({"name": name, "parameters": parameters},
                          ensure_ascii=False)

    @staticmethod
    def format_function(func: FunctionDefinition) -> str:
        params: str = ", ".join(
            f"{param_name}: {param_def.type.value}"
            for param_name, param_def in func.parameters.items()
        )
        return f"- {func.name}({params}): {func.description}"

    @staticmethod
    def _value_type(value: Any) -> ParamTypes | None:
        if isinstance(value, bool):
            return ParamTypes.BOOLEAN
        if isinstance(value, (int, float)):
            return ParamTypes.NUMBER
        if isinstance(value, str):
            return ParamTypes.STRING
        return None

    def _format_examples(
            self, examples: list[tuple[str, str, dict[str, Any]]]) -> str:
        return "\n".join(
            f"Request: {request}\nAnswer: {self.format_call(name, params)}"
            for request, name, params in examples
        )

    def _examples_for(self, func_def: FunctionDefinition
                      ) -> list[tuple[str, str, dict[str, Any]]]:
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
        return (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            f"{answer_start}"
        )

    def build_name_prompt(self, prompt: str,
                          func_defs: list[FunctionDefinition]) -> str:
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

            if len(candidates) == 1:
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

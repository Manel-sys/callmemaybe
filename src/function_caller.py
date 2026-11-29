"""Generation of a full function call for every prompt.

The FunctionCaller writes the fixed JSON structure (keys, commas and
braces) around the values, asks the decoder for the function name and
each value, and writes the results to the output file.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any
from .decoder import Decoder, DecoderError
from .validation_models import (FunctionDefinition, OutputEntry,
                                ParamDefinition, ParamTypes, PromptDescript)


class OutputError(Exception):
    """Raised when the output file cannot be written."""
    pass


class FunctionCaller:
    """Build the function calls for a list of prompts.

    Attributes:
        decoder: the decoder that generates names and values.
        func_defs: the available function definitions.
        prompts: the text of each prompt.
        func_names: the names of the available functions.
        funcs_by_name: each function definition, by name.
    """

    def __init__(self, decoder: Decoder,
                 func_defs: list[FunctionDefinition],
                 prompts: list[PromptDescript]) -> None:
        """Store the decoder, the functions and the prompts.

        Args:
            decoder: the decoder to generate with.
            func_defs: the validated function definitions.
            prompts: the validated prompts.
        """
        self.decoder: Decoder = decoder
        self.func_defs: list[FunctionDefinition] = func_defs
        self.prompts: list[str] = [item.prompt for item in prompts]
        self.func_names: list[str] = [item.name for item in func_defs]
        self.funcs_by_name: dict[str, FunctionDefinition] = {
            item.name: item for item in func_defs}

    def _append_text(self, sequence: list[int], text: str) -> None:
        """Encode a fixed piece of text and add it to the sequence.

        Args:
            sequence: the token ids so far, changed in place.
            text: the text to add, encoded in one go so it gets its
                natural tokens.

        Raises:
            LLMError: if the text cannot be encoded.
        """
        sequence.extend(self.decoder.model.encode(text))

    @staticmethod
    def _key_text(key: str, param_def: ParamDefinition) -> str:
        """Return the fixed text written before a parameter's value.

        For strings and booleans, the text ends right after the colon:
        the model writes the space itself, as part of its natural first
        token (' "...' or ' true'). For numbers and integers, the space
        is included, since digits never merge with it.

        Args:
            key: the parameter name.
            param_def: the parameter definition, for its type.

        Returns:
            The quoted key and the colon, for example '"regex":' or
            '"a": '.
        """
        if param_def.type in {ParamTypes.STRING, ParamTypes.BOOLEAN}:
            return f"{json.dumps(key)}:"
        return f"{json.dumps(key)}: "

    def _gen_value(self, sequence: list[int], param_def: ParamDefinition,
                   terminator: str) -> int | float | str | bool:
        """Generate one parameter value of the right type.

        Args:
            sequence: the token ids so far, ending with the key. The
                value and its terminator are added to it in place.
            param_def: the parameter definition, for its type.
            terminator: ',' if more parameters follow, '}' after the
                last one.

        Returns:
            The value as a Python value: float for number, int for
            integer, str for string, bool for boolean.

        Raises:
            DecoderError: if the value cannot be generated, or the type
                has no generator.
            LLMError: if the model fails while generating.
        """
        if param_def.type == ParamTypes.NUMBER:
            return self.decoder.gen_number(sequence, terminator)
        if param_def.type == ParamTypes.STRING:
            return self.decoder.gen_string(sequence, terminator)
        if param_def.type == ParamTypes.BOOLEAN:
            return self.decoder.gen_boolean(sequence, terminator)
        if param_def.type == ParamTypes.INTEGER:
            return self.decoder.gen_integer(sequence, terminator)
        raise DecoderError(
            f"Generating '{param_def.type.value}' values is not "
            "implemented yet.")

    def _gen_parameters(self, sequence: list[int],
                        func_def: FunctionDefinition
                        ) -> dict[str, int | float | str | bool]:
        """Generate every parameter of the chosen function, in order.

        The fixed text (the closing quote of the name, the keys, the
        braces) is written directly; the model only generates the
        values and their terminators. After the last value, the outer
        object is closed.

        Args:
            sequence: the token ids of the value prompt, ending right
                after the function name. Everything generated is added
                to it in place.
            func_def: the chosen function.

        Returns:
            The generated values, by parameter name, in the order of
            the definition. Empty if the function has no parameters.

        Raises:
            DecoderError: if a value cannot be generated.
            LLMError: if the model fails while generating.
        """
        params: dict[str, ParamDefinition] = func_def.parameters
        keys: list[str] = list(params)
        values: dict[str, float | str | bool] = {}

        if not keys:
            self._append_text(sequence, '", "parameters": {}}')
            return values

        self._append_text(
            sequence,
            '", "parameters": {' + self._key_text(keys[0], params[keys[0]]))

        for k, key in enumerate(keys):
            is_last: bool = k == len(keys) - 1
            terminator: str = "}" if is_last else ","

            values[key] = self._gen_value(sequence, params[key], terminator)

            if is_last:
                self._append_text(sequence, "}")
            else:
                next_key: str = keys[k + 1]
                self._append_text(
                    sequence, " " + self._key_text(next_key, params[next_key]))

        return values

    def orchestrate(self) -> list[OutputEntry]:
        """Generate a function call for every prompt.

        The function is chosen from a prompt that lists every function.
        The arguments are then generated from a shorter prompt that
        shows only the chosen function, which makes each model call
        cheaper. A prompt whose generation fails is skipped with a
        message on stderr. A progress line is printed for each prompt,
        and a total at the end.

        Returns:
            One entry for each prompt that was generated, in the order
            of the prompts.

        Raises:
            LLMError: if the model fails while generating.
        """
        results: list[OutputEntry] = []
        total_start: float = time.perf_counter()

        for prompt in self.prompts:
            start: float = time.perf_counter()
            calls_before: int = self.decoder.model_calls

            try:
                name_sequence: list[int] = self.decoder.model.encode(
                    self.decoder.build_name_prompt(prompt, self.func_defs))
                name: str = self.decoder.gen_func_name(name_sequence,
                                                       self.func_names)
                func_def: FunctionDefinition = self.funcs_by_name[name]

                sequence: list[int] = self.decoder.model.encode(
                    self.decoder.build_value_prompt(prompt, func_def))
                parameters: dict[str, int | float | str | bool] = (
                    self._gen_parameters(sequence, func_def))
            except DecoderError as e:
                print(f"Skipped '{prompt}': {e}", file=sys.stderr)
                continue

            results.append(OutputEntry(prompt=prompt, name=name,
                                       parameters=parameters))

            elapsed: float = time.perf_counter() - start
            calls: int = self.decoder.model_calls - calls_before
            print(f"{elapsed:.2f}s {calls} calls "
                  f"{name} {parameters} <- {prompt}")

        total: float = time.perf_counter() - total_start
        print(f"Total: {total:.2f}s, {len(results)}/{len(self.prompts)} "
              "prompts generated")

        return results

    @staticmethod
    def write_output_file(output_list: list[OutputEntry],
                          output_path: str) -> None:
        """Write the generated calls to a JSON file.

        The parent folders are created if needed. The file holds one
        JSON array with an object for each entry; non-ASCII characters
        are written as they are.

        Args:
            output_list: the entries to write.
            output_path: the path of the file, which is overwritten if
                it exists.

        Raises:
            OutputError: if a folder cannot be created or the file
                cannot be written.
        """
        try:
            path: Path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)

            data: list[dict[str, Any]] = [output.model_dump()
                                          for output in output_list]

            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4, ensure_ascii=False)
        except OSError as e:
            raise OutputError("Cannot write output file "
                              f"{output_path}: {e}")

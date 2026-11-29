"""Entry point of the program, run with `python -m src`.

It reads the command-line arguments and the input files, loads the
model, generates a function call for every prompt and writes them to
the output file.
"""

from .parser import Parser, ParserError
from .llm import Qwen3LLM, LLMError
from .validation_models import OutputEntry
from .decoder import Decoder, DecoderError
from .function_caller import FunctionCaller, OutputError
import sys


def main() -> None:
    """Run the whole program, from the arguments to the output file.

    Every error is caught and printed to stderr as one line, so the
    program never ends with a traceback. Errors raised by the program
    itself (ParserError, LLMError, DecoderError, OutputError) are shown
    with their type and message; any other exception is reported as an
    unexpected error.

    Raises:
        SystemExit: with status 1 if any error stops the program.
    """

    try:
        parser: Parser = Parser()
        func_defs, prompts = parser.parse()
        llm: Qwen3LLM = Qwen3LLM()
        decoder: Decoder = Decoder(llm)
        func_caller: FunctionCaller = FunctionCaller(decoder,
                                                     func_defs,
                                                     prompts)
        output_list: list[OutputEntry] = func_caller.orchestrate()
        func_caller.write_output_file(output_list, parser.func_calls_path)
    except (ParserError, LLMError, DecoderError, OutputError) as e:
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

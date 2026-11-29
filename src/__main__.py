from .parser import Parser, ParserError
from .llm import Qwen3LLM, LLMError
from .validation_models import OutputEntry
from .decoder import Decoder, DecoderError
from .function_caller import FunctionCaller, OutputError
import sys


def main() -> None:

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

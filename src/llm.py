"""Wrapper around the provided llm_sdk model.

It loads Qwen/Qwen3-0.6B, builds the vocabulary tables used by the
decoder, and turns SDK failures into LLMError.
"""

from llm_sdk import Small_LLM_Model
import numpy as np
import numpy.typing as npt
import json


class LLMError(Exception):
    """Raised when the model or its vocabulary cannot be used."""
    pass


class Qwen3LLM:
    """The Qwen3 model, with the vocabulary tables the decoder needs.

    Attributes:
        logits_size: the number of logits the model returns for each
            step. It can be larger than the vocabulary.
        decoded_vocab: the text of every token, by token id.
        allow_mask: a boolean mask over the logits, True for the
            tokens the decoder may use: tokens with a non-empty text
            that is not a fragment of a multi-byte character.
        text_to_ids: the ids of the allowed tokens, by token text.
    """

    def __init__(self, device: str = "cpu") -> None:
        """Load the model and build the vocabulary tables.

        Args:
            device: the device to run the model on, passed to the SDK.

        Raises:
            LLMError: if the model cannot be loaded or run, the
                vocabulary file cannot be read or has the wrong format,
                or a token id is outside the model's output range.
        """
        model_name: str = "Qwen/Qwen3-0.6B"

        try:
            self._model: Small_LLM_Model = Small_LLM_Model(
                model_name=model_name, device=device)

            self.logits_size: int = self._get_logits_size()
        except (OSError, MemoryError, RuntimeError, ValueError) as e:
            raise LLMError(f"Failed to load model '{model_name}': "
                           f"{type(e).__name__}: {e}")

        self.decoded_vocab: dict[int, str] = self._gen_decoded_vocab()
        self.allow_mask: npt.NDArray[np.bool_] = self._build_allow_mask()
        self.text_to_ids: dict[str, list[int]] = self._gen_text_to_ids()

    def _gen_decoded_vocab(self) -> dict[int, str]:
        """Return the decoded text of every token in the vocabulary.

        Each id from the vocabulary file is decoded on its own with the
        SDK, so the text is exactly what that token adds to a sequence,
        spaces included.

        Returns:
            The text of each token, by token id.

        Raises:
            LLMError: if the vocabulary file cannot be read, is not
                valid JSON or UTF-8, or is not a JSON object , or a token
                cannot be decoded.
        """
        try:
            vocab_path: str = self._model.get_path_to_vocab_file()

            with open(vocab_path, "r", encoding="utf-8") as f:
                vocab: dict[str, int] = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
            raise LLMError(f"Failed to read the vocabulary file: "
                           f"{type(e).__name__}: {e}")

        if not isinstance(vocab, dict):
            raise LLMError("Vocabulary file has an unexpected format: "
                           f"expected a JSON object, got "
                           f"{type(vocab).__name__}.")

        decoded_vocab: dict[int, str] = {}
        for v in vocab.values():
            decoded_vocab[v] = self.decode([v])

        return decoded_vocab

    def _gen_text_to_ids(self) -> dict[str, list[int]]:
        """Return the ids of the allowed tokens, grouped by their text.

        Several tokens can decode to the same text, so each text maps
        to a list of ids.

        Returns:
            The ids of every allowed token, by token text.
        """
        text_to_ids: dict[str, list[int]] = {}

        for token_id, token in self.decoded_vocab.items():
            if self.allow_mask[token_id]:
                if token not in text_to_ids:
                    text_to_ids[token] = []

                text_to_ids[token].append(token_id)

        return text_to_ids

    def _get_logits_size(self) -> int:
        """Return the number of logits the model gives for one step.

        It runs the model once on a short input and counts the logits.

        Returns:
            The size of the logits list.
        """
        token_ids: list[int] = self._model.encode("a").tolist()[0]
        return len(self._model.get_logits_from_input_ids(token_ids))

    def _build_allow_mask(self) -> npt.NDArray[np.bool_]:
        """Return the mask of the tokens the decoder may use.

        A token is excluded when its text is empty or contains the
        replacement character, which marks a fragment of a multi-byte
        character. Ids with no token in the vocabulary stay False.

        Returns:
            A boolean array of size logits_size.

        Raises:
            LLMError: if a token id is not smaller than logits_size.
        """
        allow_mask: npt.NDArray[np.bool_] = np.zeros(
            self.logits_size, dtype=bool)

        for token_id, token_text in self.decoded_vocab.items():
            if token_id >= self.logits_size:
                raise LLMError(f"Token id {token_id} is outside the model's"
                               f" output range ({self.logits_size})")

            if token_text != "" and "\ufffd" not in token_text:
                allow_mask[token_id] = True

        return allow_mask

    def encode(self, text: str) -> list[int]:
        """Encode a text into token ids.

        Args:
            text: the text to encode.

        Returns:
            The token ids, as a plain list.

        Raises:
            LLMError: if the SDK fails to encode the text.
        """
        try:
            tokens_list: list[int] = self._model.encode(text).tolist()[0]
        except (RuntimeError, MemoryError) as e:
            raise LLMError("Failed to encode text: "
                           f"{type(e).__name__}: {e}")

        return tokens_list

    def decode(self, ids: list[int]) -> str:
        """Decode token ids into text.

        Args:
            ids: the token ids to decode.

        Returns:
            The decoded text.

        Raises:
            LLMError: if the SDK fails to decode the ids.
        """
        try:
            text: str = self._model.decode(ids)
        except (OverflowError, TypeError, ValueError) as e:
            raise LLMError("Failed to decode token ids: "
                           f"{type(e).__name__}: {e}")

        return text

    def get_logits_from_input_ids(self,
                                  ids: list[int]
                                  ) -> npt.NDArray[np.float32]:
        """Run the model and return the logits for the next token.

        Args:
            ids: the whole token sequence so far, prompt included.

        Returns:
            One score per token id, as a float32 array of size
            logits_size.

        Raises:
            LLMError: if ids is empty, or the model fails while
                running.
        """
        if not ids:
            raise LLMError("Model does not accept an empty list of ids"
                           " and it must have at least one id.")

        try:
            logits_list: list[float] = (
                self._model.get_logits_from_input_ids(ids))

        except (MemoryError, RuntimeError) as e:
            raise LLMError("Failed while running the model: "
                           f"{type(e).__name__}: {e}")

        logits_array: npt.NDArray[np.float32] = np.array(
            logits_list, dtype=np.float32)

        return logits_array

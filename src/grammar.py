"""The JSON grammar for number and string values, as a state machine.

The decoder reads every token character by character through this
grammar, to know whether the token can come next in a value and which
state the value is in afterwards.
"""

from enum import Enum


class State(Enum):
    """A position inside a JSON value being generated.

    Number states:
        NUMBER_START: nothing written yet.
        NUMBER_AFTER_MINUS: after the minus sign.
        NUMBER_LEADING_ZERO: the integer part is a single 0.
        NUMBER_INT_DIGITS: inside the integer part, which starts
            with 1-9.
        NUMBER_AFTER_DOT: after the decimal point, before any digit.
        NUMBER_FRAC_DIGITS: inside the fractional part.

    String states:
        STRING_START: before the optional space and the opening quote.
        STRING_AFTER_SPACE: after the space, before the opening quote.
        STRING_CONTENT: inside the string, after the opening quote.
        STRING_AFTER_BACKSLASH: after a backslash, which starts an
            escape sequence.
    """

    NUMBER_START = "number_start"
    NUMBER_AFTER_MINUS = "number_after_minus"
    NUMBER_LEADING_ZERO = "number_leading_zero"
    NUMBER_INT_DIGITS = "number_int_digits"
    NUMBER_AFTER_DOT = "number_after_dot"
    NUMBER_FRAC_DIGITS = "number_frac_digits"
    STRING_START = "string_start"
    STRING_AFTER_SPACE = "string_after_space"
    STRING_CONTENT = "string_content"
    STRING_AFTER_BACKSLASH = "string_after_backslash"


class Grammar:
    """Transition rules of the number and string grammars.

    Attributes:
        NUMBER_STATES: every state a number can be in.
        NUMBER_END_STATES: the states where the number is complete, so
            a terminator may follow.
        NUMBER_ENDS: the texts that can end a number: ',' when more
            parameters follow, '}' after the last one.
        STRING_STATES: every state a string can be in.
        STRING_END_STATES: the states where the next quote closes the
            string.
        STRING_ENDS: the texts that can end a string: the closing quote
            followed by ',' or '}'.
    """

    NUMBER_STATES: tuple[State, ...] = (State.NUMBER_START,
                                        State.NUMBER_AFTER_MINUS,
                                        State.NUMBER_LEADING_ZERO,
                                        State.NUMBER_INT_DIGITS,
                                        State.NUMBER_AFTER_DOT,
                                        State.NUMBER_FRAC_DIGITS,
                                        )

    NUMBER_END_STATES: set[State] = {State.NUMBER_LEADING_ZERO,
                                     State.NUMBER_INT_DIGITS,
                                     State.NUMBER_FRAC_DIGITS,
                                     }

    NUMBER_ENDS: tuple[str, ...] = (",", "}")

    STRING_STATES: tuple[State, ...] = (State.STRING_START,
                                        State.STRING_AFTER_SPACE,
                                        State.STRING_CONTENT,
                                        State.STRING_AFTER_BACKSLASH
                                        )

    STRING_END_STATES: set[State] = {State.STRING_CONTENT}

    STRING_ENDS: tuple[str, ...] = ('",', '"}')

    @staticmethod
    def transition(state: State, char: str) -> State | None:
        """Return the state reached by writing one character.

        Numbers follow the JSON number format without an exponent: an
        optional minus, then 0 or a digit 1-9 followed by digits, then
        an optional dot followed by at least one digit. Strings accept
        an optional space and the opening quote, then any character
        except an unescaped quote and control characters; a backslash
        must be followed by one of the escape characters "\\/bfnrt.

        Args:
            state: the current state of the value.
            char: the character to write.

        Returns:
            The next state, or None if the character is not allowed in
            this state. A closing quote also returns None: strings are
            ended through the end masks, never as content.
        """
        if state == State.NUMBER_START:
            if char == "-":
                return State.NUMBER_AFTER_MINUS
            elif char in "123456789":
                return State.NUMBER_INT_DIGITS
            elif char == "0":
                return State.NUMBER_LEADING_ZERO
            else:
                return None

        if state == State.NUMBER_AFTER_MINUS:
            if char in "123456789":
                return State.NUMBER_INT_DIGITS
            elif char == "0":
                return State.NUMBER_LEADING_ZERO
            else:
                return None

        if state == State.NUMBER_LEADING_ZERO:
            if char == ".":
                return State.NUMBER_AFTER_DOT
            else:
                return None

        if state == State.NUMBER_INT_DIGITS:
            if char in "0123456789":
                return State.NUMBER_INT_DIGITS
            elif char == ".":
                return State.NUMBER_AFTER_DOT
            else:
                return None

        if state == State.NUMBER_AFTER_DOT:
            if char in "0123456789":
                return State.NUMBER_FRAC_DIGITS
            else:
                return None

        if state == State.NUMBER_FRAC_DIGITS:
            if char in "0123456789":
                return State.NUMBER_FRAC_DIGITS
            else:
                return None

        if state == State.STRING_START:
            if char == " ":
                return State.STRING_AFTER_SPACE
            elif char == '"':
                return State.STRING_CONTENT
            else:
                return None

        if state == State.STRING_AFTER_SPACE:
            if char == '"':
                return State.STRING_CONTENT
            else:
                return None

        if state == State.STRING_CONTENT:
            if char == "\\":
                return State.STRING_AFTER_BACKSLASH
            elif char == '"':
                return None
            elif ord(char) < 32:
                return None
            else:
                return State.STRING_CONTENT

        if state == State.STRING_AFTER_BACKSLASH:
            if char in '"\\/bfnrt':
                return State.STRING_CONTENT
            else:
                return None

        return None

    @staticmethod
    def transition_token(state: State, token_text: str) -> State | None:
        """Return the state reached by writing a whole token.

        The token is read one character at a time with transition(), so
        a single token can go through several states.

        Args:
            state: the current state of the value.
            token_text: the decoded text of the token. An empty text
                leaves the state unchanged.

        Returns:
            The state after the last character, or None as soon as one
            character is not allowed.
        """
        current: State = state
        for char in token_text:
            next_state: State | None = Grammar.transition(current, char)
            if next_state is None:
                return None
            current = next_state

        return current

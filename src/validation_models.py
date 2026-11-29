"""Pydantic models for the input files and the output entries.

Every function definition and prompt read from the input files is
validated with these models, and every generated call is stored as an
OutputEntry before it is written to the output file.
"""

from enum import Enum
from pydantic import BaseModel, Field, ConfigDict, field_validator
from typing import Any, Optional


class ParamTypes(str, Enum):
    """The parameter types the program can generate.

    The values are the type names used in the function definitions
    file. Since the enum also inherits from str, each member compares
    equal to its name, for example ParamTypes.STRING == "string".
    """

    STRING = "string"
    NUMBER = "number"
    BOOLEAN = "boolean"
    INTEGER = "integer"


class ParamDefinition(BaseModel):
    """The definition of one function parameter.

    Attributes:
        type: the parameter type. Any value that is not a ParamTypes
            value fails validation with an "enum" error.
        description: an optional description of the parameter.
    """

    model_config = ConfigDict(extra="forbid")
    type: ParamTypes
    description: Optional[str] = None


class ReturnDefinition(BaseModel):
    """The definition of a function's return value.

    Return values are never generated, so the type is kept as written
    and not checked against ParamTypes: a function that returns an
    unsupported type can still be called.

    Attributes:
        type: the return type, any non-blank string.
        description: an optional description of the return value.
    """

    model_config = ConfigDict(extra="forbid")
    type: str = Field(min_length=1)
    description: Optional[str] = None

    @field_validator("type")
    @classmethod
    def validate_type(cls, type: str) -> str:
        """Reject a return type made only of whitespace.

        Args:
            type: the return type read from the definitions file.

        Returns:
            The return type, unchanged.

        Raises:
            ValueError: if the type is blank. Pydantic reports it as a
                ValidationError.
        """
        if not type.strip():
            raise ValueError("Return type must not be empty in"
                             " function definitions.")

        return type


class FunctionDefinition(BaseModel):
    """The definition of one function the model can call.

    Attributes:
        name: the function name, not blank.
        description: what the function does, not blank. It is shown to
            the model in the prompts.
        parameters: the parameters, by name, in the order they must be
            generated.
        returns: the definition of the return value.
    """

    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    parameters: dict[str, ParamDefinition]
    returns: ReturnDefinition

    @field_validator("name")
    @classmethod
    def validate_name(cls, name: str) -> str:
        """Reject a function name made only of whitespace.

        Args:
            name: the function name read from the definitions file.

        Returns:
            The name, unchanged.

        Raises:
            ValueError: if the name is blank. Pydantic reports it as a
                ValidationError.
        """
        if not name.strip():
            raise ValueError("Function names must not be empty in"
                             " function definitions.")
        return name

    @field_validator("description")
    @classmethod
    def validate_description(cls, description: str) -> str:
        """Reject a function description made only of whitespace.

        Args:
            description: the description read from the definitions
                file.

        Returns:
            The description, unchanged.

        Raises:
            ValueError: if the description is blank. Pydantic reports
                it as a ValidationError.
        """
        if not description.strip():
            raise ValueError("Function descriptions must not be empty in"
                             " function definitions.")
        return description

    @field_validator("parameters")
    @classmethod
    def validate_parameter_keys(
        cls, parameters: dict[str, ParamDefinition]
    ) -> dict[str, ParamDefinition]:
        """Reject parameter names that are empty or only whitespace.

        Args:
            parameters: the parameters read from the definitions file,
                already validated as ParamDefinition objects.

        Returns:
            The parameters, unchanged.

        Raises:
            ValueError: if a parameter name is blank. Pydantic reports
                it as a ValidationError.
        """
        for key in parameters:
            if not key.strip():
                raise ValueError("Parameter names inside function definition"
                                 " must not be empty.")

        return parameters


class PromptDescript(BaseModel):
    """One prompt from the input file.

    Attributes:
        prompt: the natural-language request, not blank.
    """

    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=1)

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, prompt: str) -> str:
        """Reject a prompt made only of whitespace.

        Args:
            prompt: the prompt read from the input file.

        Returns:
            The prompt, unchanged.

        Raises:
            ValueError: if the prompt is blank. Pydantic reports it as
                a ValidationError.
        """
        if not prompt.strip():
            raise ValueError("Empty prompt found.")

        return prompt


class OutputEntry(BaseModel):
    """One generated function call, as written to the output file.

    Attributes:
        prompt: the original request.
        name: the name of the chosen function.
        parameters: the generated arguments, by name. Values keep their
            Python type (int, float, str or bool), so json.dump writes
            them with the matching JSON type.
    """

    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=1)
    name: str = Field(min_length=1)
    parameters: dict[str, Any]

    @field_validator("name")
    @classmethod
    def validate_name(cls, name: str) -> str:
        """Reject a function name made only of whitespace.

        Args:
            name: the generated function name.

        Returns:
            The name, unchanged.

        Raises:
            ValueError: if the name is blank. Pydantic reports it as a
                ValidationError.
        """
        if not name.strip():
            raise ValueError("Function name in output schema"
                             " must not be empty.")

        return name

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, prompt: str) -> str:
        """Reject a prompt made only of whitespace.

        Args:
            prompt: the original request.

        Returns:
            The prompt, unchanged.

        Raises:
            ValueError: if the prompt is blank. Pydantic reports it as
                a ValidationError.
        """
        if not prompt.strip():
            raise ValueError("Prompt in output schema must not be empty.")

        return prompt

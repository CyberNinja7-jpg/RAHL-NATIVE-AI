from tokenizer.special_tokens import INDENT_TOKEN, DEDENT_TOKEN


def process_indentation(code: str) -> str:
    """
    Detect indentation changes in source code.

    Adds INDENT and DEDENT markers to represent
    changes in code block structure.
    """

    if not isinstance(code, str):
        raise TypeError("Code must be a string.")

    lines = code.splitlines(keepends=True)

    indentation_stack = [0]
    processed_lines = []

    for line in lines:
        stripped = line.lstrip(" \t")

        # Preserve blank lines without changing indentation.
        if not stripped.strip():
            processed_lines.append(line)
            continue

        indentation = len(
            line[:len(line) - len(stripped)].expandtabs(8)
        )

        if indentation > indentation_stack[-1]:
            indentation_stack.append(indentation)
            processed_lines.append(INDENT_TOKEN)

        elif indentation < indentation_stack[-1]:

            while (
                len(indentation_stack) > 1
                and indentation < indentation_stack[-1]
            ):
                indentation_stack.pop()
                processed_lines.append(DEDENT_TOKEN)

            if indentation != indentation_stack[-1]:
                raise ValueError(
                    "Inconsistent indentation detected."
                )

        processed_lines.append(stripped)

    while len(indentation_stack) > 1:
        indentation_stack.pop()
        processed_lines.append(DEDENT_TOKEN)

    return "".join(processed_lines)

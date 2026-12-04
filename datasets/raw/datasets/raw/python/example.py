def greet(name):
    """Return a greeting for the given name."""
    return f"Hello, {name}!"


def add_numbers(a, b):
    """Add two numbers."""
    return a + b


def factorial(n):
    """Calculate the factorial of a non-negative integer."""
    if n < 0:
        raise ValueError("n must be non-negative")

    if n == 0:
        return 1

    return n * factorial(n - 1)


class Calculator:
    """A simple calculator."""

    def multiply(self, a, b):
        return a * b

    def divide(self, a, b):
        if b == 0:
            raise ZeroDivisionError("Cannot divide by zero")

        return a / b

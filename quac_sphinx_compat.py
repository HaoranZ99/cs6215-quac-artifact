"""Observe pinned QuAC candidates with the Sphinx dataclasses stub fallback."""

import argparse
import ast
from pathlib import Path
import runpy
import sys


def install():
    from typeshed_client_ex.client import Client

    original = Client.parse_ast_expr_to_lookup_result

    def parse_ast_expr_to_lookup_result(self, module_name, node):
        try:
            return original(self, module_name, node)
        except AssertionError as error:
            trace = error.__traceback__
            while trace.tb_next is not None:
                trace = trace.tb_next
            if (
                module_name == "dataclasses"
                and isinstance(node, ast.Call)
                and ast.unparse(node) == "enum.auto()"
                and error.args == ("Cannot parse call enum.auto() in module dataclasses",)
                and trace.tb_frame.f_code is original.__code__
                and trace.tb_lineno == 489
            ):
                raise KeyError("dataclasses enum.auto() stub declaration") from error
            raise

    Client.parse_ast_expr_to_lookup_result = parse_ast_expr_to_lookup_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quac_checkout", type=Path)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.arguments[-2:] != ["--project", "sphinx"] or args.arguments.count("--project") != 1:
        parser.error("this compatibility launcher requires --project sphinx")

    checkout = args.quac_checkout.resolve()
    sys.path.insert(0, str(checkout / "quac"))
    install()
    observer = Path(__file__).resolve().with_name("observe_quac.py")
    sys.argv = [str(observer), str(checkout), *args.arguments]
    runpy.run_path(str(observer), run_name="__main__")


if __name__ == "__main__":
    main()

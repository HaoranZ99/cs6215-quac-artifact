"""Run pinned QuAC with its missing-stub fallback for IPython's sys.excepthook."""

import argparse
from pathlib import Path
import runpy
import sys


def install():
    from typeshed_client_ex.client import Client
    from typeshed_client_ex.type_definitions import Subscription, TypeshedClass

    original = Client.look_up_name

    def look_up_name(self, module_name, name):
        try:
            return original(self, module_name, name)
        except AssertionError as error:
            trace = error.__traceback__
            while trace.tb_next is not None:
                trace = trace.tb_next
            frame = trace.tb_frame
            annotation = frame.f_locals.get("parsed_name_info_ast_annotation")
            if (
                (module_name, name) == ("sys", "excepthook")
                and frame.f_code is original.__code__
                and trace.tb_lineno == 262
                and isinstance(annotation, Subscription)
                and annotation.subscribed_class == TypeshedClass("typing", "Callable")
            ):
                raise KeyError("sys.excepthook Callable variable stub") from error
            error.add_note(f"QuAC Typeshed lookup: {module_name}.{name}")
            raise

    Client.look_up_name = look_up_name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quac_checkout", type=Path)
    parser.add_argument("script", type=Path)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    script = args.script.resolve()
    quac = args.quac_checkout.resolve() / "quac"
    if script == quac / "main.py":
        expected_flag = "--module-prefix"
    elif script == Path(__file__).resolve().with_name("observe_quac.py"):
        expected_flag = "--project"
    else:
        parser.error("expected the pinned QuAC CLI or frozen instrumented observer")
    if args.arguments.count(expected_flag) != 1:
        parser.error(f"{expected_flag} IPython is required")
    index = args.arguments.index(expected_flag)
    if args.arguments[index + 1:index + 2] != ["IPython"]:
        parser.error("this compatibility shim applies only to IPython")

    sys.path.insert(0, str(quac))
    install()
    sys.argv = [str(script), *args.arguments]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()

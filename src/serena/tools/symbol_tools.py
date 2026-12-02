"""
Language server-related tools
"""
# SPDX-License-Identifier: GPL-3.0-or-later

from typing import TYPE_CHECKING, Literal, cast

from serena.symbol import SymbolDictGrouper
from serena.tools import (
    EditingToolWithDiagnostics,
    Tool,
    ToolMarkerSymbolicEdit,
    ToolMarkerSymbolicRead,
)
from serena.tools.file_tools import EditApiMixin
from serena.tools.tools_base import ToolMarkerOptional

if TYPE_CHECKING:
    from serena.repl.api.lsp_api import LspApi


class LspApiMixin:
    """
    Mixin for tools which delegate to the language server API.
    The API is imported locally, since the API module refers to the tools (as corresponding tools).
    """

    def _api(self) -> "LspApi":
        from serena.repl.api.lsp_api import LspApi

        tool = cast(Tool, cast(object, self))
        return LspApi(tool.agent)


class RestartLanguageServerTool(Tool, ToolMarkerOptional, LspApiMixin):
    """Restarts the language server(s)."""

    def apply(self) -> str:
        """Use this tool only on explicit user request or after confirmation.
        It may be necessary to restart the language server if it hangs.
        """
        return self._api().restart_language_server()


class GetSymbolsOverviewTool(Tool, ToolMarkerSymbolicRead, LspApiMixin):
    """
    Gets an overview of the top-level symbols defined in a given file.
    """

    @property
    def symbol_dict_grouper(self) -> SymbolDictGrouper:
        from serena.repl.api.lsp_api import LspApi

        return LspApi.overview_grouper_

    def apply(self, relative_path: str, depth: int = -1, max_answer_chars: int = -1) -> str:
        """
        Use this tool to get a high-level understanding of the code symbols in a file.
        This should be the first tool to call when you want to understand a new file, unless you already know
        what you are looking for.

        :param relative_path: the relative path to the file to get the overview of
        :param depth: depth up to which descendants shall be retrieved.
            Default (-1) results in a language specific choice: 1 for java and kotlin and 0 for other languages
        :param max_answer_chars: if the overview is longer than this number of characters,
            no content will be returned. -1 means the default value from the config will be used.
            Don't adjust unless there is really no other way to get the content required for the task.
        :return: a JSON object containing symbols grouped by kind in a compact format.
        """
        return self._api().get_symbols_overview(relative_path, depth=depth, max_answer_chars=max_answer_chars).represent()


class FindSymbolTool(Tool, ToolMarkerSymbolicRead, LspApiMixin):
    """
    Performs a global (or local) search using the language server backend.
    """

    @property
    def symbol_dict_grouper(self) -> SymbolDictGrouper:
        from serena.repl.api.lsp_api import LspApi

        return LspApi.find_symbol_dict_grouper_

    def apply(
        self,
        name_path_pattern: str,
        depth: int = 0,
        relative_path: str = "",
        include_body: bool = False,
        include_info: bool = False,
        include_kinds: list[int] = [],  # noqa: B006
        exclude_kinds: list[int] = [],  # noqa: B006
        substring_matching: bool = False,
        max_matches: int = -1,
        max_answer_chars: int = -1,
    ) -> str:
        """
        Finds symbols and code entities (classes, methods, etc.) based on the given name path pattern.
        The returned symbol information can be used for edits or further queries.
        Specify `depth > 0` to also retrieve children/descendants (e.g., methods of a class).

        A name path is a path in the symbol tree *within a source file*.
        For example, the method `my_method` defined in class `MyClass` would have the name path `MyClass/my_method`.
        If a symbol is overloaded (e.g., in Java), a 0-based index is appended (e.g. "MyClass/my_method[0]") to
        uniquely identify it.

        To search for a symbol, you provide a name path pattern that is used to match against name paths.
        It can be
         * a simple name (e.g. "method"), which will match any symbol with that name
         * a relative path like "class/method", which will match any symbol with that name path suffix
         * an absolute name path "/class/method" (absolute name path), which requires an exact match of the full name path within the source file.
        Append an index `[i]` to match a specific overload only, e.g. "MyClass/my_method[1]".

        :param name_path_pattern: the name path matching pattern (see above)
        :param depth: depth up to which descendants shall be retrieved (e.g. use 1 to also retrieve immediate children;
            for the case where the symbol is a class, this will return its methods).
            Ignored if `include_body=True`. Default 0.
        :param relative_path: (optional) restrict search to this file or directory. If None, searches entire codebase.
            If a directory is passed, the search will be restricted to the files in that directory.
            If a file is passed, the search will be restricted to that file.
            If you have some knowledge about the codebase, you should use this parameter, as it will significantly
            speed up the search as well as reduce the number of results.
        :param include_body: If True, include the symbol's source code. Use judiciously.
        :param include_info: whether to include additional info (hover-like, typically including docstring and signature),
            about the symbol (ignored if include_body is True). Info is never included for child symbols.
            Note: Depending on the language, this can be slow (e.g., C/C++).
        :param include_kinds: (optional) limits results to the given LSP symbol kinds (integers)
        :param exclude_kinds: (optional) list of LSP symbol kinds (integers) to exclude.
        :param substring_matching: If True, use substring matching for the last segment of `name_path_pattern`
            (i.e. the name of the symbol, e.g. "foo" in "Class/foo" or "my_method" in "my_method").
        :param max_matches: Maximum number of permitted matches. If exceeded, a shortened result is returned
             which allows refining the search. -1 (default) means no limit. Set to 1 to search for a unique symbol.
        :param max_answer_chars: max result length; -1 for default
        :return: symbols (with locations) matching the name.
        """
        return (
            self._api()
            .find_symbol(
                name_path_pattern,
                depth=depth,
                relative_path=relative_path,
                include_body=include_body,
                include_info=include_info,
                include_kinds=include_kinds,
                exclude_kinds=exclude_kinds,
                substring_matching=substring_matching,
                max_matches=max_matches,
                max_answer_chars=max_answer_chars,
            )
            .represent()
        )

    @classmethod
    def get_param_aliases(cls) -> dict[str, str]:
        return {"name_path": "name_path_pattern"}


class FindReferencingSymbolsTool(Tool, ToolMarkerSymbolicRead, LspApiMixin):
    """
    Finds symbols that reference the given symbol
    """

    @property
    def symbol_dict_grouper(self) -> SymbolDictGrouper:
        from serena.repl.api.lsp_api import LspApi

        return LspApi.references_grouper_

    def apply(
        self,
        name_path: str,
        relative_path: str,
        include_kinds: list[int] = [],  # noqa: B006
        exclude_kinds: list[int] = [],  # noqa: B006
        max_answer_chars: int = -1,
    ) -> str:
        """
        Finds references to the symbol at the given `name_path`. The result will contain metadata about the referencing symbols
        as well as a short code snippet around the reference.

        :param name_path: name path of the symbol
        :param relative_path: the relative path to the file containing the symbol for which to find references.
        :param include_kinds: (optional) limits results to the given LSP symbol kinds (integers)
        :param exclude_kinds: optional list of LSP symbol kinds (integers) to exclude.
        :param max_answer_chars: max result length; -1 for default
        :return: a list of JSON objects with the symbols referencing the requested symbol
        """
        return (
            self._api()
            .find_referencing_symbols(
                name_path, relative_path, include_kinds=include_kinds, exclude_kinds=exclude_kinds, max_answer_chars=max_answer_chars
            )
            .represent()
        )


class FindImplementationsTool(Tool, ToolMarkerSymbolicRead, LspApiMixin):
    """
    Finds the implementations of a symbol
    """

    def apply(
        self,
        name_path: str,
        relative_path: str,
        include_info: bool = False,
        include_kinds: list[int] = [],  # noqa: B006
        exclude_kinds: list[int] = [],  # noqa: B006
        max_answer_chars: int = -1,
    ) -> str:
        """
        Finds implementations of the symbol at the given `name_path`.

        :param name_path: the symbol's name path
        :param relative_path: the relative path to the file containing the symbol for which to find implementations.
            Note that here you can't pass a directory but must pass a file.
        :param include_info: whether to include additional info (hover-like, typically including docstring and signature),
            about the implementing symbols.
        :param include_kinds: (optional) limits results to the given LSP symbol kinds (integers)
        :param exclude_kinds: (optional) list of LSP symbol kinds (integers) to exclude.
        :param max_answer_chars: max result length; -1 for default
        :return: a list of JSON objects with the symbols implementing the requested symbol
        """
        return (
            self._api()
            .find_implementations(
                name_path,
                relative_path,
                include_info=include_info,
                include_kinds=include_kinds,
                exclude_kinds=exclude_kinds,
                max_answer_chars=max_answer_chars,
            )
            .represent()
        )


class FindDeclarationTool(Tool, ToolMarkerSymbolicRead, LspApiMixin):
    """
    Finds the declaration/definition of a symbol
    """

    def apply(
        self,
        relative_path: str,
        regex: str,
        containing_symbol_name_path: str | None = None,
        include_body: bool = False,
        include_info: bool = False,
    ) -> str:
        r"""
        Finds the declaration of a symbol.

        :param relative_path: the relative path to the source file containing the symbol for which to find the declaration.
        :param regex: a regular expression with one group, where the group matches the symbol for which to perform the lookup.
            For example, to find the declaration of the `process` method in a call like `obj.process()`,
            pass an expression like "obj\.(process)\(process_input_arg=37\)".
            Prefer regexes with sufficiently large context around the group to render the match unambiguous.
            Uses Python syntax with MULTILINE and DOTALL flags enabled.
        :param containing_symbol_name_path: optional name path of a containing symbol whose body shall be searched instead of the full file.
        :param include_body: whether to include the symbol's body in the result. Default False.
        :param include_info: whether to include additional info (hover-like). Default False.
        """
        relative_path = self._sanitize_input_param(relative_path)
        regex = self._sanitize_input_param(regex)
        return (
            self._api()
            .find_declaration(
                relative_path,
                regex,
                containing_symbol_name_path=containing_symbol_name_path,
                include_body=include_body,
                include_info=include_info,
            )
            .represent()
        )


class GetDiagnosticsForFileTool(Tool, ToolMarkerSymbolicRead, LspApiMixin):
    """
    Retrieves diagnostics for a file (grouped by symbol or as 0-based LSP JSON with working-set
    cross-file error reporting) and manages bounded working-set buffer pinning.

    Invariants:
    - Unsupported file extensions return empty diagnostics cleanly without raising errors.
    - Push-diagnostics waits are strictly bounded (<= 3.0s) so ``TaskExecutor`` never stalls.
    Threading:
    - Executed on the serialized ``SerenaAgent`` ``TaskExecutor`` thread.
    Error behavior:
    - Raises ``ValueError`` for paths outside untrusted project roots or invalid line/severity/format inputs.
    """

    def apply(
        self,
        relative_path: str,
        start_line: int = 0,
        end_line: int = -1,
        min_severity: int = 4,
        max_answer_chars: int = -1,
        keep_open: bool = True,
        warm_only: bool = False,
        deleted: bool = False,
        output_format: Literal["grouped", "lsp_json"] = "grouped",
    ) -> str:
        """
        Gets diagnostics for a file. In ``grouped`` mode, diagnostics are grouped as
        ``relative_path -> severity -> name_path -> diagnostics_results`` (using ``<file>`` when unmapped).
        In ``lsp_json`` mode, returns ``{"file": ..., "diagnostics": [...], "others": [...]}`` including
        up to 5 other pinned working-set files with Error-level (``severity == 1``) diagnostics.

        :param relative_path: the relative path to the file to inspect.
        :param start_line: the first 0-based line to include. Defaults to 0.
        :param end_line: the last 0-based line to include. Defaults to -1, which means until the end of the file.
        :param min_severity: minimum LSP severity to include, where 1=Error, 2=Warning, 3=Information, 4=Hint.
            Diagnostics with lower-or-equal numeric severity are returned.
        :param max_answer_chars: max result length; -1 for default
        :param keep_open: whether to pin the file open in the bounded working-set LRU cache. Defaults to True.
        :param warm_only: when True, syncs filesystem changes, pins the file open in any matching LS, and returns ``"{}"`` immediately.
        :param deleted: when True, unpins and closes the buffer if open, syncs filesystem changes, and returns ``"{}"`` immediately.
        :param output_format: ``"grouped"`` (default) or ``"lsp_json"`` for raw 0-based LSP diagnostics plus cross-file ``others``.
        :return: diagnostics formatted according to ``output_format``, or ``"{}"`` for ``warm_only`` / ``deleted``.
        """
        return (
            self._api()
            .get_diagnostics_for_file(
                relative_path,
                start_line=start_line,
                end_line=end_line,
                min_severity=min_severity,
                max_answer_chars=max_answer_chars,
                keep_open=keep_open,
                warm_only=warm_only,
                deleted=deleted,
                output_format=output_format,
            )
            .represent()
        )


class FindIncomingCallsTool(Tool, ToolMarkerSymbolicRead, LspApiMixin):
    """
    Finds incoming callers of a symbol via LSP ``prepareCallHierarchy`` -> ``incomingCalls``.

    Invariants:
    - Excludes module-level import statements and ignored paths, returning enclosing caller symbols
      with 0-based/1-based lines and inline call-site snippets.
    Threading:
    - Executed on the serialized ``SerenaAgent`` ``TaskExecutor`` thread.
    Error behavior:
    - Raises ``ValueError`` if neither ``name_path`` nor both 0-based ``(line, column)`` are provided,
      or if the file/symbol cannot be resolved.
    """

    def apply(
        self,
        relative_path: str,
        name_path: str = "",
        line: int | None = None,
        column: int | None = None,
        max_answer_chars: int = -1,
    ) -> str:
        """
        Finds incoming calls (callers) to the symbol identified by ``name_path`` or 0-based ``(line, column)``
        in ``relative_path`` using LSP call hierarchy.

        :param relative_path: relative path to the file containing the target symbol.
        :param name_path: optional name path of the symbol within ``relative_path``.
        :param line: optional 0-based line number of the symbol identifier when ``name_path`` is omitted.
        :param column: optional 0-based column number of the symbol identifier when ``name_path`` is omitted.
        :param max_answer_chars: max result length; -1 for default.
        :return: JSON list of callers with ``from_symbol``, ``kind``, ``relative_path``, ``symbol_line`` (0-based) + ``symbol_line_1based`` (1-based), and ``call_sites`` with ``line`` (0-based), ``line_1based`` (1-based), ``column``, and inline ``snippet`` preview (no ``grep`` needed for line numbers or call previews).
        """
        return self._api().find_incoming_calls(
            relative_path,
            name_path=name_path,
            line=line,
            column=column,
            max_answer_chars=max_answer_chars,
        )


class FindOutgoingCallsTool(Tool, ToolMarkerSymbolicRead, LspApiMixin):
    """
    Finds outgoing callees invoked by a symbol via LSP ``prepareCallHierarchy`` -> ``outgoingCalls``.

    Invariants:
    - Excludes module-level import statements and ignored paths, reporting 0-based/1-based ``symbol_line``
      and caller-file ``call_sites`` with inline call-site snippets.
    Threading:
    - Executed on the serialized ``SerenaAgent`` ``TaskExecutor`` thread.
    Error behavior:
    - Raises ``ValueError`` if neither ``name_path`` nor both 0-based ``(line, column)`` are provided,
      or if the file/symbol cannot be resolved.
    """

    def apply(
        self,
        relative_path: str,
        name_path: str = "",
        line: int | None = None,
        column: int | None = None,
        max_answer_chars: int = -1,
    ) -> str:
        """
        Finds outgoing calls (callees) made from the symbol identified by ``name_path`` or 0-based
        ``(line, column)`` in ``relative_path`` using LSP call hierarchy.

        :param relative_path: relative path to the file containing the caller symbol.
        :param name_path: optional name path of the symbol within ``relative_path``.
        :param line: optional 0-based line number of the symbol identifier when ``name_path`` is omitted.
        :param column: optional 0-based column number of the symbol identifier when ``name_path`` is omitted.
        :param max_answer_chars: max result length; -1 for default.
        :return: JSON list of callees with ``to_symbol``, ``kind``, ``relative_path``, ``symbol_line`` (0-based) + ``symbol_line_1based`` (1-based), and ``call_sites`` with ``line`` (0-based), ``line_1based`` (1-based), ``column``, and inline ``snippet`` preview (no ``grep`` needed for line numbers or call previews).
        """
        return self._api().find_outgoing_calls(
            relative_path,
            name_path=name_path,
            line=line,
            column=column,
            max_answer_chars=max_answer_chars,
        )


class GetHoverInfoTool(Tool, ToolMarkerSymbolicRead, LspApiMixin):
    """
    Retrieves hover type/signature/docstring markdown for a symbol or position via LSP ``textDocument/hover``.

    Invariants:
    - Returns stripped hover text or ``""`` when no hover information exists at the target position.
    Threading:
    - Executed on the serialized ``SerenaAgent`` ``TaskExecutor`` thread.
    Error behavior:
    - Raises ``ValueError`` if neither ``name_path`` nor both 0-based ``(line, column)`` are provided,
      or if the file/symbol cannot be resolved.
    """

    def apply(
        self,
        relative_path: str,
        name_path: str = "",
        line: int | None = None,
        column: int | None = None,
        max_answer_chars: int = -1,
    ) -> str:
        """
        Gets hover documentation and type signature for the symbol identified by ``name_path`` or
        0-based ``(line, column)`` in ``relative_path``.

        :param relative_path: relative path to the file containing the target symbol or expression.
        :param name_path: optional name path of the symbol within ``relative_path``.
        :param line: optional 0-based line number when ``name_path`` is omitted.
        :param column: optional 0-based column number when ``name_path`` is omitted.
        :param max_answer_chars: max result length; -1 for default.
        :return: hover markdown/contents string, or empty string if none is available.
        """
        return self._api().get_hover_info(
            relative_path,
            name_path=name_path,
            line=line,
            column=column,
            max_answer_chars=max_answer_chars,
        )


class GetDiagnosticsForSymbolTool(Tool, ToolMarkerSymbolicRead, ToolMarkerOptional, LspApiMixin):
    """
    Gets diagnostics for a symbol and, optionally, for symbols that reference it.
    """

    def apply(
        self,
        name_path: str,
        reference_file: str = "",
        check_symbol_references: bool = False,
        min_severity: int = 4,
        max_answer_chars: int = -1,
    ) -> str:
        """
        Gets diagnostics for the specified symbol. When `check_symbol_references` is true, diagnostics for all
        referencing symbols are also included. The result is grouped as
        `relative_path -> severity -> name_path -> diagnostics_results`.

        :param name_path: the name path of the symbol to inspect.
        :param reference_file: optional file path used to disambiguate the symbol search.
        :param check_symbol_references: whether to additionally collect diagnostics for symbols that reference the symbol.
        :param min_severity: minimum LSP severity to include, where 1=Error, 2=Warning, 3=Information, 4=Hint.
            Diagnostics with lower-or-equal numeric severity are returned.
        :param max_answer_chars: max result length; -1 for default
        :return: grouped diagnostics for the requested symbol and, optionally, its referencing symbols.
        """
        return (
            self._api()
            .get_diagnostics_for_symbol(
                name_path,
                reference_file=reference_file,
                check_symbol_references=check_symbol_references,
                min_severity=min_severity,
                max_answer_chars=max_answer_chars,
            )
            .represent()
        )


class ReplaceSymbolBodyTool(EditingToolWithDiagnostics, EditApiMixin):
    """
    Replaces the full definition of a symbol using the language server backend.
    """

    def apply(
        self,
        name_path: str,
        relative_path: str,
        body: str,
    ) -> str:
        r"""
        Replaces the body of the given symbol.

        IMPORTANT: Only replace symbol bodies if you have previously made a retrieval with include_body=True and thus know what
        constitutes the body!

        :param name_path: name path of the symbol whose body to replace
        :param relative_path: the relative path to the file containing the symbol
        :param body: the new symbol body. The symbol body is the definition of a symbol
            in the programming language, including e.g. the signature line for functions.
            Depending on the language, it may or may not include a preceding docstring or other preceding annotations.
        """
        with self.diagnostics_context(relative_path) as diagnostics_context:
            result = self._api().replace_symbol_body(name_path, relative_path, body)
            return diagnostics_context.format_result(result)


class InsertAfterSymbolTool(EditingToolWithDiagnostics, EditApiMixin):
    """
    Inserts content after the end of the definition of a given symbol.
    """

    def apply(
        self,
        name_path: str,
        relative_path: str,
        body: str,
    ) -> str:
        """
        Use this to insert code after a class/method/function definition.
        Don't use to insert after assignments (constants, fields).

        :param name_path: name path of the symbol after which to insert content
        :param relative_path: the relative path to the file containing the symbol
        :param body: the body/content to be inserted. The inserted code shall begin with the next line after
            the symbol.
        """
        with self.diagnostics_context(relative_path) as diagnostics_context:
            result = self._api().insert_after_symbol(name_path, relative_path, body)
            return diagnostics_context.format_result(result)


class InsertBeforeSymbolTool(EditingToolWithDiagnostics, EditApiMixin):
    """
    Inserts content before the beginning of the definition of a given symbol.
    """

    def apply(
        self,
        name_path: str,
        relative_path: str,
        body: str,
    ) -> str:
        """
        Inserts the given content before the beginning of the definition of the given symbol (via the symbol's location).
        A typical use case is to insert a new class, function, method, field or variable assignment; or
        a new import statement before the first symbol in the file.

        :param name_path: name path of the symbol before which to insert content
        :param relative_path: the relative path to the file containing the symbol
        :param body: the body/content to be inserted before the line in which the referenced symbol is defined
        """
        with self.diagnostics_context(relative_path) as diagnostics_context:
            result = self._api().insert_before_symbol(name_path, relative_path, body)
            return diagnostics_context.format_result(result)


class RenameSymbolTool(Tool, ToolMarkerSymbolicEdit, LspApiMixin):
    """
    Renames a symbol throughout the codebase using language server refactoring capabilities.
    For JB, we use a separate tool.
    """

    def apply(
        self,
        name_path: str,
        relative_path: str,
        new_name: str,
    ) -> str:
        """
        Renames the symbol with the given `name_path` to `new_name` throughout the entire codebase.
        Note: for languages with method overloading, like Java, name_path may have to include a method's
        signature to uniquely identify a method.

        :param name_path: name path of the symbol to rename
        :param relative_path: the relative path to the file containing the symbol to rename
        :param new_name: the new name for the symbol
        :return: result summary indicating success or failure
        """
        return self._api().rename_symbol(name_path, relative_path, new_name)


class SafeDeleteSymbol(Tool, ToolMarkerSymbolicEdit, LspApiMixin):
    def apply(
        self,
        name_path_pattern: str,
        relative_path: str,
    ) -> str:
        """
        Deletes the symbol if it is safe to do so (i.e., if there are no references to it)
        or returns a list of references to it.

        :param name_path_pattern: name path of the symbol to delete
        :param relative_path: the relative path to the file containing the symbol to delete
        """
        return self._api().safe_delete_symbol(name_path_pattern, relative_path)

# SPDX-FileCopyrightText: 2026 F4E
#
# SPDX-License-Identifier: EUPL-1.2

"""Bridge Python-side UI state to facts known only by the browser.

Panel runs in notebooks, servers, and editor webviews, which do not offer the
same browser capabilities.  ``FrontendContext`` keeps those runtime facts out
of ``ViewConfig`` and uses a scoped ReactiveHTML probe to report them after a
component is displayed.  Add browser-only behavior here, but never use it to
change geometry, render configuration, history, or model data.  Every context
belongs to one component and must be closed with that component.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from importlib import metadata, util
import os
from typing import Callable

import panel as pn
import param


@dataclass(frozen=True)
class FrontendCapabilities:
    """Facts and observed browser capabilities kept outside viewer state."""

    runtime: str = "unknown"
    host_hint: str = "unknown"
    bidirectional_comms: bool = False
    notebook_push: bool = False
    fullscreen: bool = False
    resize_observer: bool = False
    vscode_theme_variables: bool = False
    host_messaging: bool = False
    document_available: bool = False


class BrowserCapabilityProbe(pn.reactive.ReactiveHTML):
    """Small, scoped browser-to-Python capability handshake for one viewer."""

    root_selector = param.String()
    report = param.String(default="")
    action_failure = param.String(default="")

    _template = '<div style="display:none"></div>'
    _scripts = {
        "render": """
          const root = document.querySelector(data.root_selector)
          if (!root) return
          // Lumino's CommandRegistry explicitly ignores key events whose
          // target or ancestor carries this attribute. Unlike propagation
          // timing tricks, this works with JupyterLab's capture-phase shortcut
          // processing and Panel's nested shadow roots.
          root.setAttribute('data-lm-suppress-shortcuts', 'true')
          state.shortcut_guard_root = root

          // Panel widgets live in nested shadow roots. Their keyboard events
          // are composed and otherwise continue into Jupyter's command-mode
          // shortcuts (for example 1-6 changing the notebook cell type).
          // Listen during bubbling so the input receives the key first, then
          // contain it before it reaches the notebook host.
          if (state.keyboard_guard_root && state.keyboard_guard) {
            for (const name of ['keydown', 'keypress', 'keyup'])
              state.keyboard_guard_root.removeEventListener(name, state.keyboard_guard)
          }
          state.keyboard_guard = (event) => {
            const editable = event.composedPath().some((node) => {
              if (!node || typeof node.matches !== 'function') return false
              return node.matches(
                'input, textarea, select, [contenteditable=""], ' +
                '[contenteditable="true"], [role="textbox"]'
              )
            })
            if (editable) event.stopPropagation()
          }
          state.keyboard_guard_root = root
          for (const name of ['keydown', 'keypress', 'keyup'])
            root.addEventListener(name, state.keyboard_guard)

          const style = getComputedStyle(root)
          data.report = JSON.stringify({
            fullscreen: Boolean(document.fullscreenEnabled && root.requestFullscreen),
            resize_observer: Boolean(window.ResizeObserver),
            vscode_theme_variables: Boolean(style.getPropertyValue('--vscode-editor-foreground').trim()),
            host_messaging: false,
          })
        """,
        "remove": """
          if (state.keyboard_guard_root && state.keyboard_guard) {
            for (const name of ['keydown', 'keypress', 'keyup'])
              state.keyboard_guard_root.removeEventListener(name, state.keyboard_guard)
          }
          state.keyboard_guard = null
          state.keyboard_guard_root = null
          if (state.shortcut_guard_root)
            state.shortcut_guard_root.removeAttribute('data-lm-suppress-shortcuts')
          state.shortcut_guard_root = null
        """,
    }


class FrontendContext:
    """Lifecycle owner for frontend-specific delivery and capability state."""

    def __init__(self, capabilities: FrontendCapabilities | None = None):
        self.capabilities = capabilities or self._initial_capabilities()
        # An injected snapshot is an explicit test/integration result. The
        # default Python-side snapshot still needs a browser capability probe.
        self._browser_capabilities_reported = capabilities is not None
        self._closed = False
        self._attached = False
        self._last_delivery_outcome = "not_attempted"
        self._last_failure = None
        self._callbacks: list[Callable[[FrontendCapabilities], None]] = []
        self._probe = None
        self._probe_watchers = []

    @staticmethod
    def _initial_capabilities() -> FrontendCapabilities:
        """Collect reliable Python-side facts without claiming a browser host."""
        served = bool(pn.state.served)
        document_available = pn.state.curdoc is not None
        notebook = False
        try:
            from IPython import get_ipython
            notebook = get_ipython() is not None
        except ImportError:
            pass
        host_hint = "vscode" if (os.environ.get("VSCODE_PID") or os.environ.get("VSCODE_CWD")) else "unknown"
        runtime = "server" if served else "notebook" if notebook else "unknown"
        notebook_support = util.find_spec("jupyter_bokeh") is not None
        return FrontendCapabilities(
            runtime=runtime,
            host_hint=host_hint,
            bidirectional_comms=served or (notebook and notebook_support),
            notebook_push=notebook and notebook_support,
            document_available=document_available,
        )

    def watch(self, callback: Callable[[FrontendCapabilities], None]) -> None:
        """Notify presentation code when browser facts arrive or change."""
        self._callbacks.append(callback)

    def attach(self, root_selector: str):
        """Return the scoped browser probe after the viewer has been composed."""
        if self._closed:
            return None
        if self._probe is not None:
            return self._probe
        self._attached = True
        self._probe = BrowserCapabilityProbe(root_selector=root_selector)
        self._probe_watchers = [
            self._probe.param.watch(self._browser_reported, "report"),
            self._probe.param.watch(self._browser_action_failed, "action_failure"),
        ]
        return self._probe

    def _browser_reported(self, event) -> None:
        if self._closed or not event.new:
            return
        import json

        try:
            report = json.loads(event.new)
        except (TypeError, ValueError):
            self._last_failure = "invalid_browser_capability_report"
            return
        values = {
            name: bool(report[name])
            for name in ("fullscreen", "resize_observer", "vscode_theme_variables", "host_messaging")
            if name in report
        }
        if values.get("vscode_theme_variables") and self.capabilities.host_hint == "unknown":
            values["host_hint"] = "vscode"
        self._browser_capabilities_reported = True
        self._set_capabilities(replace(self.capabilities, **values), force=True)

    def _browser_action_failed(self, event) -> None:
        if not self._closed and event.new:
            self._last_failure = event.new

    def report_capabilities(self, **values) -> None:
        """Testable public entry point for a trusted browser capability report."""
        if self._closed:
            return
        self._browser_capabilities_reported = True
        allowed = set(FrontendCapabilities.__dataclass_fields__)
        self._set_capabilities(replace(self.capabilities, **{
            name: value for name, value in values.items() if name in allowed
        }), force=True)

    def report_action_failure(self, category: str) -> None:
        """Record a user-initiated browser action failure without raising."""
        if not self._closed:
            self._last_failure = category

    def _set_capabilities(self, capabilities: FrontendCapabilities, force: bool = False) -> None:
        if not force and capabilities == self.capabilities:
            return
        self.capabilities = capabilities
        for callback in tuple(self._callbacks):
            callback(capabilities)

    def deliver(self, operation) -> bool:
        """Perform one synchronous, lifecycle-safe frontend model update."""
        if self._closed or not self._attached and self.capabilities.runtime == "unknown":
            self._last_delivery_outcome = "retained_unattached"
            return False
        try:
            operation()
        except Exception as exc:  # delivery must preserve the last valid result
            self._last_delivery_outcome = "failed"
            self._last_failure = type(exc).__name__
            return False
        self._last_delivery_outcome = "delivered"
        return True

    @property
    def delivery_path(self) -> str:
        """Describe the supported synchronous path selected for this context."""
        if self.capabilities.runtime == "server" and self.capabilities.document_available:
            return "server_document"
        if self.capabilities.runtime == "notebook" and self.capabilities.notebook_push:
            return "notebook_push"
        if self._attached:
            return "attached_direct"
        return "retained_until_attached"

    @property
    def panel_notebook_comms(self) -> str | None:
        """Select Panel's live widget transport for an in-kernel notebook.

        Panel's default notebook MIME bundle can render a visually complete
        but disconnected document in editor frontends. In that state local
        accordion JavaScript still works, while button events and Python-side
        source updates never cross the browser/kernel boundary. The
        jupyter-bokeh widget transport is already a viewer dependency; VS Code
        needs Panel's display workaround on top of that same transport.
        """
        if (self.capabilities.runtime != "notebook" or
                not self.capabilities.notebook_push):
            return None
        return "vscode" if self.capabilities.host_hint == "vscode" else "ipywidgets"

    @property
    def browser_capabilities_reported(self) -> bool:
        """Whether a browser (or explicit integration) supplied capabilities."""
        return self._browser_capabilities_reported

    def diagnostics(self) -> dict:
        """Return non-sensitive support information without viewer/model data."""
        def version(package):
            try:
                return metadata.version(package)
            except metadata.PackageNotFoundError:
                return None

        return {
            "panel_version": version("panel"),
            "bokeh_version": version("bokeh"),
            "runtime_facts": {
                "runtime": self.capabilities.runtime,
                "document_available": self.capabilities.document_available,
                "bidirectional_comms": self.capabilities.bidirectional_comms,
                "notebook_push": self.capabilities.notebook_push,
            },
            "host_hint": self.capabilities.host_hint,
            "observed_capabilities": {
                "fullscreen": self.capabilities.fullscreen,
                "resize_observer": self.capabilities.resize_observer,
                "vscode_theme_variables": self.capabilities.vscode_theme_variables,
                "host_messaging": self.capabilities.host_messaging,
            },
            "capabilities": asdict(self.capabilities),
            "attached": self._attached,
            "browser_capabilities_reported": self.browser_capabilities_reported,
            "closed": self._closed,
            "last_delivery_outcome": self._last_delivery_outcome,
            "delivery_path": self.delivery_path,
            "last_failure": self._last_failure,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._probe is not None:
            for watcher in self._probe_watchers:
                self._probe.param.unwatch(watcher)
        self._callbacks.clear()
        self._probe = None
        self._probe_watchers.clear()

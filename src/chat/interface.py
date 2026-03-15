"""Interactive terminal chat interface with rich rendering, streaming, and session management."""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text
from rich.rule import Rule

from src.backends.base import InferenceBackend
from src.utils.vram import check_vram_warning, format_vram_status, get_vram_usage

console = Console()

# Directory for chat history and saved sessions
SESSIONS_DIR = Path(__file__).parent.parent.parent / "sessions"
HISTORY_FILE = Path(__file__).parent.parent.parent / ".chat_history"


HELP_TEXT = """
[bold cyan]Commands:[/bold cyan]
  [green]/clear[/green]          Clear conversation history
  [green]/stats[/green]          Show GPU VRAM usage and generation speed
  [green]/system[/green]         Change the system prompt
  [green]/model[/green]          Show current model info
  [green]/save[/green] [dim]<name>[/dim]   Save conversation to a file
  [green]/load[/green] [dim]<name>[/dim]   Load a saved conversation
  [green]/export[/green] [dim]<file>[/dim] Export chat as markdown
  [green]/sessions[/green]       List saved sessions
  [green]/temp[/green] [dim]<value>[/dim]  Change temperature (0.0-2.0)
  [green]/ctx[/green]            Show context usage estimate
  [green]/raw[/green]            Toggle raw/markdown output mode
  [green]/help[/green]           Show this help
  [green]/quit[/green]           Exit the chat

[bold cyan]Tips:[/bold cyan]
  - Press Enter to send, Ctrl+C to interrupt generation
  - Previous inputs accessible via Up/Down arrow keys
  - Code blocks in responses are syntax-highlighted
"""


class ChatInterface:
    """Interactive terminal chat with rich rendering and session management."""

    def __init__(
        self,
        backend: InferenceBackend,
        system_prompt: str = "You are a helpful assistant.",
        max_tokens: int = 2048,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repeat_penalty: float = 1.1,
    ):
        self.backend = backend
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.repeat_penalty = repeat_penalty
        self.messages: list[dict] = []
        self.total_tokens_generated = 0
        self.total_generation_time = 0.0
        self.render_markdown = True  # Toggle for rich vs raw output
        self._session_start = datetime.now()

        # Ensure directories exist
        SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

    def _build_messages(self) -> list[dict]:
        """Build the full message list with system prompt."""
        return [{"role": "system", "content": self.system_prompt}] + self.messages

    def _estimate_context_tokens(self) -> int:
        """Rough token estimate: ~4 chars per token for English."""
        total_chars = sum(len(m["content"]) for m in self._build_messages())
        return total_chars // 4

    def _handle_command(self, user_input: str) -> str | None:
        """Handle slash commands. Returns 'quit' to exit, 'handled' if processed, None otherwise."""
        parts = user_input.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        if cmd in ("/quit", "/exit"):
            console.print("[yellow]Goodbye![/yellow]")
            return "quit"

        if cmd == "/clear":
            count = len(self.messages)
            self.messages.clear()
            self.total_tokens_generated = 0
            self.total_generation_time = 0.0
            console.print(f"[green]Cleared {count} messages. Context reset.[/green]")
            return "handled"

        if cmd == "/help":
            console.print(Panel(HELP_TEXT, title="Help", border_style="cyan"))
            return "handled"

        if cmd == "/stats":
            self._show_stats()
            return "handled"

        if cmd == "/system":
            if arg:
                self.system_prompt = arg
                console.print(f"[green]System prompt updated.[/green]")
            else:
                console.print(f"[dim]Current: {self.system_prompt}[/dim]")
                try:
                    new_prompt = input("New system prompt (empty to keep): ").strip()
                    if new_prompt:
                        self.system_prompt = new_prompt
                        console.print("[green]System prompt updated.[/green]")
                except (EOFError, KeyboardInterrupt):
                    pass
            return "handled"

        if cmd == "/model":
            self._show_model_info()
            return "handled"

        if cmd == "/save":
            name = arg or f"session-{self._session_start.strftime('%Y%m%d-%H%M%S')}"
            self._save_session(name)
            return "handled"

        if cmd == "/load":
            if not arg:
                console.print("[red]Usage: /load <session-name>[/red]")
                return "handled"
            self._load_session(arg)
            return "handled"

        if cmd == "/sessions":
            self._list_sessions()
            return "handled"

        if cmd == "/export":
            filename = arg or f"chat-{datetime.now().strftime('%Y%m%d-%H%M%S')}.md"
            self._export_markdown(filename)
            return "handled"

        if cmd == "/temp":
            if not arg:
                console.print(f"[cyan]Current temperature: {self.temperature}[/cyan]")
                return "handled"
            try:
                val = float(arg)
                if not 0.0 <= val <= 2.0:
                    console.print("[red]Temperature must be between 0.0 and 2.0[/red]")
                    return "handled"
                self.temperature = val
                console.print(f"[green]Temperature set to {val}[/green]")
            except ValueError:
                console.print("[red]Invalid temperature value.[/red]")
            return "handled"

        if cmd == "/ctx":
            est_tokens = self._estimate_context_tokens()
            console.print(f"[cyan]Estimated context usage: ~{est_tokens} tokens[/cyan]")
            console.print(f"[dim]{len(self.messages)} messages in conversation[/dim]")
            return "handled"

        if cmd == "/raw":
            self.render_markdown = not self.render_markdown
            mode = "Markdown" if self.render_markdown else "Raw"
            console.print(f"[green]Output mode: {mode}[/green]")
            return "handled"

        console.print(f"[red]Unknown command: {cmd}. Type /help for available commands.[/red]")
        return "handled"

    def _show_model_info(self) -> None:
        """Display model and generation settings."""
        table = Table(title="Model Info", show_header=False, border_style="cyan")
        table.add_column("Key", style="bold")
        table.add_column("Value")

        if hasattr(self.backend, "model_name"):
            table.add_row("Model", self.backend.model_name)
        if hasattr(self.backend, "load_time"):
            table.add_row("Load Time", f"{self.backend.load_time:.1f}s")
        table.add_row("Temperature", str(self.temperature))
        table.add_row("Top P", str(self.top_p))
        table.add_row("Max Tokens", str(self.max_tokens))
        table.add_row("Repeat Penalty", str(self.repeat_penalty))
        table.add_row("System Prompt", self.system_prompt[:80] + ("..." if len(self.system_prompt) > 80 else ""))

        console.print(table)

    def _show_stats(self) -> None:
        """Display VRAM and generation stats in a formatted table."""
        # VRAM usage
        try:
            usage = get_vram_usage()
            vram_table = Table(title="GPU VRAM Usage", border_style="green")
            vram_table.add_column("GPU", style="cyan")
            vram_table.add_column("Used", justify="right")
            vram_table.add_column("Total", justify="right")
            vram_table.add_column("Free", justify="right", style="yellow")
            vram_table.add_column("Usage", justify="right")

            for idx in sorted(usage.keys()):
                info = usage[idx]
                pct = info["used_mb"] / info["total_mb"] * 100
                bar_len = 20
                filled = int(pct / 100 * bar_len)
                bar = "█" * filled + "░" * (bar_len - filled)
                color = "green" if pct < 70 else ("yellow" if pct < 90 else "red")
                vram_table.add_row(
                    f"GPU {idx}",
                    f"{info['used_mb'] / 1024:.1f} GB",
                    f"{info['total_mb'] / 1024:.1f} GB",
                    f"{info['free_mb'] / 1024:.1f} GB",
                    f"[{color}]{bar} {pct:.0f}%[/{color}]",
                )
            console.print(vram_table)
        except Exception as e:
            console.print(f"[red]VRAM query failed: {e}[/red]")

        # Generation stats
        stats_table = Table(title="Session Stats", show_header=False, border_style="blue")
        stats_table.add_column("Metric", style="bold")
        stats_table.add_column("Value")

        stats_table.add_row("Messages", str(len(self.messages)))
        stats_table.add_row("Est. Context Tokens", f"~{self._estimate_context_tokens()}")
        stats_table.add_row("Tokens Generated", str(self.total_tokens_generated))

        if self.total_generation_time > 0:
            avg_tps = self.total_tokens_generated / self.total_generation_time
            stats_table.add_row("Avg Speed", f"{avg_tps:.1f} tokens/sec")
            stats_table.add_row("Total Gen Time", f"{self.total_generation_time:.1f}s")

        uptime = datetime.now() - self._session_start
        stats_table.add_row("Session Uptime", str(uptime).split(".")[0])

        console.print(stats_table)

    def _save_session(self, name: str) -> None:
        """Save current conversation to a JSON file."""
        filepath = SESSIONS_DIR / f"{name}.json"
        data = {
            "system_prompt": self.system_prompt,
            "messages": self.messages,
            "temperature": self.temperature,
            "saved_at": datetime.now().isoformat(),
            "total_tokens": self.total_tokens_generated,
            "model": getattr(self.backend, "model_name", "unknown"),
        }
        filepath.write_text(json.dumps(data, indent=2, ensure_ascii=False))
        console.print(f"[green]Session saved: {filepath}[/green]")

    def _load_session(self, name: str) -> None:
        """Load a conversation from a JSON file."""
        filepath = SESSIONS_DIR / f"{name}.json"
        if not filepath.exists():
            # Try without .json extension
            filepath = SESSIONS_DIR / name
            if not filepath.exists():
                console.print(f"[red]Session not found: {name}[/red]")
                return

        try:
            data = json.loads(filepath.read_text())
            self.messages = data.get("messages", [])
            if "system_prompt" in data:
                self.system_prompt = data["system_prompt"]
            if "temperature" in data:
                self.temperature = data["temperature"]
            console.print(
                f"[green]Loaded session: {len(self.messages)} messages, "
                f"saved {data.get('saved_at', 'unknown')}[/green]"
            )
        except (json.JSONDecodeError, KeyError) as e:
            console.print(f"[red]Failed to load session: {e}[/red]")

    def _list_sessions(self) -> None:
        """List all saved sessions."""
        sessions = sorted(SESSIONS_DIR.glob("*.json"))
        if not sessions:
            console.print("[dim]No saved sessions.[/dim]")
            return

        table = Table(title="Saved Sessions", border_style="cyan")
        table.add_column("Name", style="green")
        table.add_column("Messages", justify="right")
        table.add_column("Saved At")
        table.add_column("Model")

        for s in sessions:
            try:
                data = json.loads(s.read_text())
                table.add_row(
                    s.stem,
                    str(len(data.get("messages", []))),
                    data.get("saved_at", "?")[:19],
                    data.get("model", "?"),
                )
            except Exception:
                table.add_row(s.stem, "?", "?", "?")

        console.print(table)

    def _export_markdown(self, filename: str) -> None:
        """Export conversation as a markdown file."""
        if not filename.endswith(".md"):
            filename += ".md"

        filepath = SESSIONS_DIR / filename
        lines = [
            f"# Chat Export - {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            f"",
            f"**Model:** {getattr(self.backend, 'model_name', 'unknown')}  ",
            f"**System Prompt:** {self.system_prompt}  ",
            f"**Temperature:** {self.temperature}  ",
            f"",
            "---",
            "",
        ]

        for msg in self.messages:
            role = msg["role"].capitalize()
            lines.append(f"### {role}")
            lines.append("")
            lines.append(msg["content"])
            lines.append("")
            lines.append("---")
            lines.append("")

        filepath.write_text("\n".join(lines), encoding="utf-8")
        console.print(f"[green]Exported to: {filepath}[/green]")

    def _render_response(self, text: str) -> None:
        """Render the complete response with markdown formatting."""
        if self.render_markdown and text.strip():
            console.print()
            console.print(Markdown(text))
        # Raw mode already printed token-by-token

    def _stream_response(self) -> str:
        """Stream a response from the backend, printing tokens as they arrive."""
        full_response = []
        token_count = 0
        start_time = time.time()
        first_token_time = None

        # Show thinking spinner until first token arrives
        console.print(Rule(style="dim"))
        console.print("[bold cyan]Assistant[/bold cyan]")

        try:
            for token in self.backend.chat(
                messages=self._build_messages(),
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                repeat_penalty=self.repeat_penalty,
                stream=True,
            ):
                if first_token_time is None:
                    first_token_time = time.time()

                if not self.render_markdown:
                    # Raw mode: print token by token
                    sys.stdout.write(token)
                    sys.stdout.flush()

                full_response.append(token)
                token_count += 1

        except KeyboardInterrupt:
            console.print("\n[dim italic](Generation interrupted)[/dim italic]")

        elapsed = time.time() - start_time
        self.total_tokens_generated += token_count
        self.total_generation_time += elapsed

        response_text = "".join(full_response)

        # Render with markdown if enabled
        if self.render_markdown:
            self._render_response(response_text)
        else:
            print()  # Newline after raw output

        # Print generation stats
        if elapsed > 0 and token_count > 0:
            tps = token_count / elapsed
            ttft = (first_token_time - start_time) if first_token_time else 0
            stats_parts = [
                f"{token_count} tokens",
                f"{tps:.1f} tok/s",
                f"{elapsed:.1f}s total",
            ]
            if ttft > 0.1:
                stats_parts.append(f"TTFT {ttft:.2f}s")
            console.print(f"[dim]({' | '.join(stats_parts)})[/dim]")

        # Check VRAM warnings
        try:
            usage = get_vram_usage()
            warning = check_vram_warning(usage)
            if warning:
                console.print(f"[bold red]Warning: {warning}[/bold red]")
        except Exception:
            pass

        return response_text

    def run(self) -> None:
        """Run the interactive chat loop."""
        # Build startup banner
        model_name = getattr(self.backend, "model_name", "unknown")
        load_time = getattr(self.backend, "load_time", 0)

        banner_lines = [
            "[bold]GPU Splitter Chat[/bold]",
            f"[dim]Model: {model_name} | Temp: {self.temperature} | Loaded in {load_time:.1f}s[/dim]",
        ]

        # Show VRAM usage in banner
        try:
            usage = get_vram_usage()
            banner_lines.append(f"[dim]{format_vram_status(usage)}[/dim]")
        except Exception:
            pass

        banner_lines.append("[dim]Type /help for commands | Ctrl+C to interrupt[/dim]")

        console.print(Panel("\n".join(banner_lines), style="cyan", padding=(1, 2)))

        # Setup prompt session with persistent history
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        session = PromptSession(
            history=FileHistory(str(HISTORY_FILE)),
        )

        while True:
            try:
                console.print()
                user_input = session.prompt(
                    HTML("<ansibrightgreen><b>You &gt; </b></ansibrightgreen>"),
                )
            except (EOFError, KeyboardInterrupt):
                console.print("\n[yellow]Goodbye![/yellow]")
                break

            user_input = user_input.strip()
            if not user_input:
                continue

            # Handle commands
            if user_input.startswith("/"):
                result = self._handle_command(user_input)
                if result == "quit":
                    break
                continue

            # Add user message
            self.messages.append({"role": "user", "content": user_input})

            # Generate response
            response = self._stream_response()

            if response:
                self.messages.append({"role": "assistant", "content": response})

        # Auto-save on exit if there are messages
        if self.messages:
            auto_name = f"autosave-{self._session_start.strftime('%Y%m%d-%H%M%S')}"
            self._save_session(auto_name)
            console.print(f"[dim]Session auto-saved as '{auto_name}'[/dim]")

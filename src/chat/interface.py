"""Interactive terminal chat interface with streaming output."""

import sys
import time

from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.key_binding import KeyBindings
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from src.backends.base import InferenceBackend
from src.utils.vram import check_vram_warning, format_vram_status, get_vram_usage

console = Console()


HELP_TEXT = """
[bold]Commands:[/bold]
  /clear    - Clear conversation history
  /stats    - Show GPU VRAM usage and stats
  /system   - Change system prompt
  /model    - Show current model info
  /help     - Show this help
  /quit     - Exit the chat

[bold]Tips:[/bold]
  - Just type your message and press Enter to send
  - Use Shift+Enter for multi-line input (if supported)
  - Streaming responses appear token-by-token
"""


class ChatInterface:
    """Interactive terminal chat with streaming support."""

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

    def _build_messages(self) -> list[dict]:
        """Build the full message list with system prompt."""
        return [{"role": "system", "content": self.system_prompt}] + self.messages

    def _handle_command(self, user_input: str) -> bool:
        """Handle slash commands. Returns True if a command was handled."""
        cmd = user_input.strip().lower()

        if cmd == "/quit" or cmd == "/exit":
            console.print("[yellow]Goodbye![/yellow]")
            return True  # Signal to exit

        if cmd == "/clear":
            self.messages.clear()
            console.print("[green]Conversation cleared.[/green]")
            return True

        if cmd == "/help":
            console.print(HELP_TEXT)
            return True

        if cmd == "/stats":
            self._show_stats()
            return True

        if cmd == "/system":
            console.print(f"[dim]Current: {self.system_prompt}[/dim]")
            try:
                new_prompt = input("New system prompt (empty to keep): ").strip()
                if new_prompt:
                    self.system_prompt = new_prompt
                    console.print("[green]System prompt updated.[/green]")
            except (EOFError, KeyboardInterrupt):
                pass
            return True

        if cmd == "/model":
            if hasattr(self.backend, "model_name"):
                console.print(f"[cyan]Model: {self.backend.model_name}[/cyan]")
            if hasattr(self.backend, "load_time"):
                console.print(f"[dim]Load time: {self.backend.load_time:.1f}s[/dim]")
            return True

        return False

    def _show_stats(self) -> None:
        """Display VRAM and generation stats."""
        try:
            usage = get_vram_usage()
            console.print(f"\n[bold]VRAM:[/bold] {format_vram_status(usage)}")
        except Exception:
            console.print("[red]Could not query VRAM.[/red]")

        console.print(f"[bold]Conversation:[/bold] {len(self.messages)} messages")

        if self.total_generation_time > 0:
            avg_tps = self.total_tokens_generated / self.total_generation_time
            console.print(
                f"[bold]Generation:[/bold] {self.total_tokens_generated} tokens, "
                f"{avg_tps:.1f} tokens/sec avg"
            )
        console.print()

    def _stream_response(self) -> str:
        """Stream a response from the backend, printing tokens as they arrive."""
        full_response = []
        token_count = 0
        start_time = time.time()

        console.print("[bold green]Assistant:[/bold green] ", end="")

        try:
            for token in self.backend.chat(
                messages=self._build_messages(),
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                repeat_penalty=self.repeat_penalty,
                stream=True,
            ):
                sys.stdout.write(token)
                sys.stdout.flush()
                full_response.append(token)
                token_count += 1
        except KeyboardInterrupt:
            console.print("\n[dim](Generation interrupted)[/dim]")

        elapsed = time.time() - start_time
        self.total_tokens_generated += token_count
        self.total_generation_time += elapsed

        # Print generation stats
        if elapsed > 0 and token_count > 0:
            tps = token_count / elapsed
            print()  # Newline after response
            console.print(
                f"[dim]({token_count} tokens, {tps:.1f} tok/s, {elapsed:.1f}s)[/dim]"
            )
        else:
            print()

        # Check VRAM warnings
        try:
            usage = get_vram_usage()
            warning = check_vram_warning(usage)
            if warning:
                console.print(f"[bold red]{warning}[/bold red]")
        except Exception:
            pass

        return "".join(full_response)

    def run(self) -> None:
        """Run the interactive chat loop."""
        console.print(
            Panel(
                "[bold]GPU Splitter Chat[/bold]\n"
                "Type your message and press Enter. Use /help for commands.",
                style="cyan",
            )
        )

        session = PromptSession()

        while True:
            try:
                user_input = session.prompt(
                    HTML("<ansigreen><b>You: </b></ansigreen>"),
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
                if user_input.strip().lower() in ("/quit", "/exit"):
                    break
                continue

            # Add user message
            self.messages.append({"role": "user", "content": user_input})

            # Generate response
            response = self._stream_response()

            if response:
                self.messages.append({"role": "assistant", "content": response})

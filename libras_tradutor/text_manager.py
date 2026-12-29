"""
text_manager.py - Formação e edição do texto reconhecido.

Classe pura (sem interface gráfica), fácil de testar. A interface chama os
métodos e depois exibe `text`. Quando o usuário corrige o texto à mão, a
interface chama set_text() para manter tudo sincronizado.
"""

from __future__ import annotations


class TextManager:
    def __init__(self) -> None:
        self._text = ""
        self.completed_words: list[str] = []   # palavras concluídas nesta sessão

    # ------------------------------------------------------------- leitura
    @property
    def text(self) -> str:
        return self._text

    @property
    def is_empty(self) -> bool:
        return not self._text.strip()

    def current_word(self) -> str:
        """Palavra que está sendo formada (após o último espaço)."""
        return self._text.split(" ")[-1] if self._text else ""

    # ------------------------------------------------------------- edição
    def add_letter(self, letter: str) -> None:
        """
        Adiciona uma letra reconhecida. Rótulos com mais de um caractere
        (sinais de palavras cadastrados pelo usuário) entram como palavra
        inteira, separada por espaços.
        """
        letter = letter.strip()
        if not letter:
            return
        if len(letter) == 1:
            self._text += letter
        else:
            if self._text and not self._text.endswith((" ", "\n")):
                self._finish_word()
                self._text += " "
            self._text += letter + " "
            self.completed_words.append(letter)

    def add_space(self) -> str | None:
        """Insere um espaço (sem duplicar). Retorna a palavra concluída, se houver."""
        if not self._text or self._text.endswith((" ", "\n")):
            return None
        word = self._finish_word()
        self._text += " "
        return word

    def add_newline(self) -> None:
        if self._text and not self._text.endswith("\n"):
            self._finish_word()
            self._text = self._text.rstrip(" ") + "\n"

    def backspace(self) -> None:
        """Apaga o último caractere."""
        self._text = self._text[:-1]

    def clear(self) -> str:
        """Limpa tudo e devolve o texto anterior (para guardar no histórico)."""
        old = self._text
        self._finish_word()
        self._text = ""
        return old

    def set_text(self, text: str) -> None:
        """Correção manual feita pelo usuário no campo de texto."""
        self._text = text

    # ------------------------------------------------------------- interno
    def _finish_word(self) -> str | None:
        word = self.current_word().strip()
        if word:
            self.completed_words.append(word)
            return word
        return None

"""
speech.py - Leitura do texto em voz alta (Text-to-Speech) com pyttsx3.

O pyttsx3 usa o sintetizador do próprio sistema operacional (SAPI5 no
Windows, NSSpeechSynthesizer no macOS, eSpeak no Linux), portanto funciona
offline.

Cada leitura roda em um PROCESSO separado. Isso permite interromper a fala
na hora (basta encerrar o processo) — algo que o pyttsx3 não faz de forma
confiável quando roda em uma thread — e evita travar a interface.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import queue

log = logging.getLogger(__name__)

# Termos usados para encontrar automaticamente uma voz em português do Brasil
_PT_HINTS = ("pt-br", "pt_br", "ptbr", "brazil", "brasil", "portuguese", "português",
             "maria", "daniel", "francisca", "antonio", "thalita")


def _pick_voice(voices, preferred_id: str = ""):
    """Escolhe a voz: a configurada pelo usuário ou a primeira em pt-BR."""
    if preferred_id:
        for v in voices:
            if v.id == preferred_id:
                return v
    for v in voices:
        blob = " ".join([str(v.id), str(v.name), " ".join(map(str, getattr(v, "languages", []) or []))])
        if any(h in blob.lower() for h in _PT_HINTS):
            return v
    return None


def _speak_worker(text: str, rate: int, voice_id: str, status_q) -> None:
    """Executado no processo filho."""
    try:
        import pyttsx3

        engine = pyttsx3.init()
        voice = _pick_voice(engine.getProperty("voices"), voice_id)
        if voice is not None:
            engine.setProperty("voice", voice.id)
            status_q.put(("voice", voice.name))
        else:
            status_q.put(("warn", "Nenhuma voz em português encontrada; usando a voz padrão do sistema."))
        engine.setProperty("rate", int(rate))
        engine.say(text)
        engine.runAndWait()
        status_q.put(("done", ""))
    except Exception as exc:  # pragma: no cover - depende do sistema
        status_q.put(("error", f"Falha na síntese de voz: {exc}"))


def _list_voices_worker(out_q) -> None:
    try:
        import pyttsx3

        engine = pyttsx3.init()
        out_q.put([(v.id, v.name) for v in engine.getProperty("voices")])
    except Exception as exc:  # pragma: no cover
        out_q.put(("error", str(exc)))


class SpeechEngine:
    """Controla a reprodução de voz (iniciar, parar, saber se está falando)."""

    def __init__(self, rate: int = 170, voice_id: str = ""):
        self.rate = rate
        self.voice_id = voice_id
        self._proc: mp.Process | None = None
        self._status: mp.Queue | None = None
        self.last_text = ""

    def configure(self, rate: int | None = None, voice_id: str | None = None) -> None:
        if rate is not None:
            self.rate = int(rate)
        if voice_id is not None:
            self.voice_id = voice_id

    def speak(self, text: str) -> bool:
        """Começa a ler o texto. Se já estiver falando, recomeça do início."""
        text = " ".join(text.split())          # quebras de linha/espaços extras
        if not text:
            return False
        self.stop()
        # Em minúsculas o sintetizador lê como palavra, e não soletra siglas.
        self.last_text = text
        self._status = mp.Queue()
        self._proc = mp.Process(
            target=_speak_worker,
            args=(text.lower(), self.rate, self.voice_id, self._status),
            daemon=True,
        )
        self._proc.start()
        return True

    def replay(self) -> bool:
        return self.speak(self.last_text)

    def stop(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=2)
        self._proc = None

    def is_speaking(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def poll_messages(self) -> list[tuple[str, str]]:
        """Mensagens enviadas pelo processo de voz (voz escolhida, avisos, erros)."""
        msgs = []
        if self._status is None:
            return msgs
        while True:
            try:
                msgs.append(self._status.get_nowait())
            except (queue.Empty, OSError, ValueError):
                break
        return msgs

    @staticmethod
    def list_voices(timeout: float = 15.0) -> list[tuple[str, str]]:
        """Lista (id, nome) das vozes instaladas no sistema."""
        q: mp.Queue = mp.Queue()
        p = mp.Process(target=_list_voices_worker, args=(q,), daemon=True)
        p.start()
        try:
            result = q.get(timeout=timeout)
        except queue.Empty:
            result = []
        finally:
            p.join(timeout=1)
            if p.is_alive():
                p.terminate()
        if isinstance(result, tuple):   # ("error", msg)
            log.warning("Não foi possível listar vozes: %s", result[1])
            return []
        return result

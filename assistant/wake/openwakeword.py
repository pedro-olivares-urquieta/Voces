"""Wake word opcional. NO forma parte del MVP.

Si más adelante se entrena una frase en español (p. ej. "Oye Nova"),
evaluarla específicamente. Los modelos preentrenados de openWakeWord
están en inglés y no deben asumirse suficientes.
"""

from __future__ import annotations


class WakeWordDetector:
    name = "none"
    enabled = False

    def feed(self, frame) -> bool:
        return False

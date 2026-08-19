"""Enrollment de voz: 10–20 frases con estilo variado. No una sola grabación."""

from __future__ import annotations

ENROLL_PROMPTS: list[tuple[str, str]] = [
    ("normal", "Hola, estoy grabando una muestra de mi voz en tono normal."),
    ("normal", "Cachai que esto es para que el asistente local me reconozca."),
    ("normal", "Hoy en la pega tengo que revisar el FortiGate y SentinelOne."),
    ("normal", "El bajo Markbass y el Jazz Bass de MusicMan suenan bacán juntos."),
    ("rapida", "Oye weón, pásame las lucas al tiro que tengo que pagar el completo."),
    ("rapida", "Action1, MIDI, Aguilar y Bergonzi, todo junto y rápido."),
    ("lenta", "Uno. Dos. Tres. Hablo despacio para calibrar el embedding."),
    ("lenta", "Thelonious Monk tocaba el piano con un tiempo muy particular."),
    ("suave", "Estoy hablando un poco más bajo, cerca del micrófono."),
    ("fuerte", "Ahora subo un poco el volumen, sin gritar, para variar la energía."),
    ("normal", "Mi nombre es el usuario de este computador y vivo en Chile."),
    ("normal", "Si otra persona habla, el sistema no debería responder."),
    ("normal", "Necesito que comprendas chilenismos sin convertirme al español de España."),
    ("rapida", "Al tiro revisamos la wea del proyecto y después el carrete."),
    ("normal", "Esta es una frase extra para robustecer el centroide de mi voz."),
]


def next_prompts(already: int, target: int = 12) -> list[tuple[str, str]]:
    target = min(max(target, 10), 20)
    return ENROLL_PROMPTS[already:target]

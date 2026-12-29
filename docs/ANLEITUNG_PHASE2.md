# Phase 2 auf dem PC ausführen

ENTWURF

## Gut zu wissen

- **`lost points`** ist der wichtigste Wert im Log: Punkte pro Entscheidung, die das neue Netz nach Urteil des Lehrers verschenkt, gemessen an Partien, aus denen es nicht gelernt hat. 0 wäre genau wie der Lehrer. Die Werte der Gegenspieler sind in Punkten des Alleinspielers.
- `error` ist der Abstand der Kartenwerte vom Lehrer, `result` der Abstand vom echten Ergebnis. `s per million` ist die reine Lernzeit dieses Netzes für 1 Mio. Entscheidungen.
- Gespeichert werden nur gemittelte Gewichte (`net_<Millionen>.pth`), ein `_ema` gibt es hier nicht.

## Bei Problemen

| Meldung | Lösung |
|---|---|
| `CUDA out of memory` | `--games 4096`, danach auch `--batch-size 1024` |

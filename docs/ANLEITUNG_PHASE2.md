# Phase 2 auf dem PC ausführen

Das bisher beste Modell (der **Lehrer**) bringt neuen Netzen bei, was es kann: Es spielt Millionen Partien und bewertet bei jeder Entscheidung alle Karten, die neuen Netze lernen diese Werte.

**Ziel:** ein neues Netz, das fast so stark ist wie der Lehrer, aber besser weiterlernen kann. Stärker als der Lehrer wird es erst in Phase 3, wenn es selbst weiterspielt.

Alle Befehle im Hauptordner des Repos ausführen. `D` ist das Farbspiel, der Grand folgt in Schritt 6. Bestehende Ordner werden nur gelesen.

| Schritt | Rechnet auf | Dauer (geschätzt) | Frage |
|---|---|---|---|
| 1. Kurztest | GPU | 10 Minuten | Läuft alles, und wie schnell? |
| 2. Auswahl | GPU, danach CPU | 4–6 Stunden | Welcher Aufbau lernt am besten? |
| 3. Übertragung | GPU | 5–8 Stunden | Der Gewinner lernt lange |
| 4. Abnahme | CPU | 10 Minuten | Wie nah ist er am Lehrer? |
| 5. Erweitertes altes Netz | GPU | 6–9 Stunden | Zweiter Weg mit wenig Risiko |
| 6. Grand | GPU | 2 Nächte | Dasselbe für den Grand |

Die Zeiten für die GPU sind aus dem Tempo von Phase 1 hochgerechnet, nicht gemessen. Das wirkliche Tempo zeigt Schritt 1, danach steht in jeder Ausgabe die Restzeit.

TODO

## Gut zu wissen

- **`lost points`** ist der wichtigste Wert im Log: Punkte pro Entscheidung, die das neue Netz nach Urteil des Lehrers verschenkt, gemessen an Partien, aus denen es nicht lernt. 0 wäre genau wie der Lehrer. Bei den Gegenspielern sind es Punkte des Alleinspielers.
- `error` ist der Abstand der Kartenwerte zum Lehrer, `result` der Abstand zum echten Ergebnis, `s per million` die Lernzeit dieses Netzes für 1 Mio. Entscheidungen.

# Phase 2 auf dem PC ausführen

Das bisher beste Modell (der **Lehrer**) bringt neuen Netzen bei, was es kann: Es spielt Millionen Partien und bewertet bei jeder Entscheidung alle Karten, die neuen Netze lernen diese Werte.

**Ziel:** ein neues Netz, das fast so stark ist wie der Lehrer, aber besser weiterlernen kann. Stärker als der Lehrer soll es erst in Phase 3 werden, wenn es selbst weiterspielt. In der Cloud kam ein neues Netz nach 30 Mio. Entscheidungen auf −1,5 ± 0,6 an `models/latest` heran, auf dem PC sind es bis zu 2.000 Mio.

Alle Befehle im Hauptordner des Repos ausführen. `D` ist das Farbspiel, der Grand folgt in Schritt 6. Bestehende Ordner werden nur gelesen, jeder Lauf bekommt einen eigenen unter `models/checkpoints`.

| Schritt | Rechnet auf | Dauer (geschätzt) | Frage |
|---|---|---|---|
| 1. Kurztest | GPU | 10 Minuten | Läuft alles, und wie schnell? |
| 2. Auswahl | GPU, danach CPU | 4–6 Stunden, 1. Nacht | Welcher Aufbau lernt am besten? |
| 3. Altes Netz weitertrainieren | GPU, danach CPU | 8–10 Stunden, 2. Nacht | Hilft ein größeres Netz, und gibt es einen stärkeren Lehrer? |
| 4. Übertragung | GPU | 4–8 Stunden, 3. Nacht | Der Gewinner aus Schritt 2 lernt zehnmal so lange |
| 5. Abnahme | CPU | 10 Minuten | Wie nah ist er am Lehrer? |
| 6. Grand | GPU | 11–15 Stunden, 4. und 5. Nacht | Dasselbe für den Grand |

Die Zeiten sind aus dem Tempo von Phase 1 hochgerechnet, nicht gemessen. Das wirkliche Tempo zeigt Schritt 1, danach steht in jeder Ausgabe die Restzeit. Alle Läufe zusammen brauchen rund 25 GB Speicherplatz.

## 0. Vorbereitung

```sh
git pull
python -m unittest skatzero.test.unit.test_new_networks skatzero.test.unit.test_distill
```

Die Tests müssen mit `OK` enden (rund 2 Minuten).

## 1. Kurztest

```sh
python distill.py D kurztest_D --teacher main_D:23200_ema --nets v0 v1 v2 v3 v4 v4-1024x6 --decisions 10
```

Sechs Netze lernen gleichzeitig aus denselben Partien. Jede Minute erscheint eine Zeile pro Netz.

- **Weiter, wenn** der Lauf ohne Fehler endet und `lost points` bei allen Netzen deutlich gesunken ist.
- Rechts steht für jedes Netz die Lernzeit für 1 Mio. Entscheidungen (`s per million`).

## 2. Auswahl

14 Netze lernen gleichzeitig, danach spielt jedes ein Duell gegen den Lehrer. Am besten über Nacht. Das Zeichen `;` startet den zweiten Befehl nach dem ersten.

```sh
python distill.py D auswahl_D --teacher main_D:23200_ema --nets v0 v1 v2 v3 v4 v4-1024x6 v4-value v4-steps v4+winner v4+points v4+highest v4+sums v4+level v4+suits --decisions 200; python compare_nets.py D auswahl_D --base v4 --deals 200000
```

Zeigt die Restzeit nach einigen Minuten mehr als 8 Stunden, mit Strg+C beenden und denselben Befehl mit `--decisions 100` fortsetzen.

| Name | Bedeutung |
|---|---|
| `v0` | Alter Aufbau, nur zum Vergleich |
| `v1`, `v2`, `v4` | Residual-Netz, Spielverlauf als LSTM, pro Karte oder pro Stich |
| `v3` | Wie `v2`, Gegenspieler zusätzlich mit CBAM |
| `-1024x6` | Größer: 1024 breit, 6 Blöcke statt 512 und 4 |
| `-value` | Eine Zahl pro Karte statt 6 Ergebnisklassen und Augen |
| `-steps` | Drücken in zwei Schritten statt 66 Paare |
| `+winner`, `+points`, `+highest` | Zusätzliche Eingaben: wer den Stich hat, Augen im Stich, höchste Karte je Farbe |
| `+sums` | Augen beider Seiten als „mindestens n Augen“ |
| `+level` | Reizhöhe als nötige Spielstufe, nur für die Gegenspieler |
| `+suits` | Eindeutige Farbsortierung |

Die Tabelle am Ende zeigt in der Spalte `compared to v4` den Abstand zum Grundnetz `v4`. **So wählst du aus:**

1. **Aufbau:** Bei `v4` bleiben, außer `v1`, `v2` oder `v3` ist mindestens 2 Standardfehler besser (`+0.60 +- 0.20` wären 3). `v0` zeigt nur, was der neue Aufbau gegenüber dem alten bringt.
2. **Varianten:** Jede übernehmen, die mindestens 2 Standardfehler besser ist als `v4`. Alle lassen sich kombinieren, zum Beispiel `v4-1024x6-steps+winner+sums`.
3. **Größe:** Ebenso mit `-1024x6`. Ohne klaren Vorteil ist das kleine Netz besser, weil es in Phase 3 viel schneller lernt.

In den kleinen Cloud-Läufen lagen `v4` und `v1` vorn, das größere Netz war etwas besser, die zusätzlichen Eingaben und das Drücken in zwei Schritten brachten nichts Messbares (D.7 im [Verbesserungsplan](VERBESSERUNGSPLAN.md)). Mit 100-mal so vielen Daten kann das anders aussehen.

Die Tabelle liegt auch in `testresults/auswahl_D.csv`. Bist du unsicher, schick sie mir.

## 3. Altes Netz weitertrainieren und erweitern

Zwei Läufe ab `main_D`, einmal unverändert und einmal größer. `--grow` baut zusätzliche Residual-Blöcke ein, die am Anfang nichts bewirken. Das größere Netz startet also genau so stark wie `main_D`.

```sh
python train_fast.py D weiter_D --init main_D --frames 2000 --lr-decay 1000 --ema 0.999 --coach --amp --save-interval 200
python train_fast.py D gross_D --init main_D --frames 2000 --lr-decay 1000 --ema 0.999 --coach --amp --save-interval 200 --grow 1024x4
python duel.py D gross_D:last_ema weiter_D:last_ema --deals 200000
python duel.py D gross_D:last_ema main_D:23200_ema --deals 200000
python duel.py D weiter_D:last_ema main_D:23200_ema --deals 200000
```

- **Das größere Netz lohnt sich, wenn** es im ersten Duell mindestens 2 Standardfehler besser ist. Dann ist es auch ein Kandidat für Phase 3, mit wenig Risiko.
- **Neuer Lehrer** für Schritt 4 wird das stärkere der beiden, wenn es mindestens 2 Standardfehler besser ist als `main_D`. Sonst bleibt es `main_D:23200_ema`.

## 4. Übertragung

Der Gewinner aus Schritt 2 lernt zehnmal so lange vom stärksten Modell. In der zweiten Hälfte spielt er die Hälfte der Positionen selbst, damit er auch Lagen lernt, in die nur er gerät.

```sh
python distill.py D netz_D --teacher main_D:23200_ema --nets v4 --decisions 2000 --student-games 0.5
```

`--teacher` und `--nets` an die Ergebnisse aus Schritt 2 und 3 anpassen, zum Beispiel `--teacher gross_D:last_ema --nets v4-1024x6+winner`. Lag der Gewinner in Schritt 2 schon bei einem `score` von −0,5 oder besser, genügen `--decisions 1000`. Strg+C beendet den Lauf und speichert, derselbe Befehl setzt ihn fort.

## 5. Abnahme

Duell gegen den Lehrer aus Schritt 4:

```sh
python duel.py D netz_D:last main_D:23200_ema --deals 200000
```

| Score | Bedeutung |
|---|---|
| ab −0,5 | Ziel erreicht |
| −0,5 bis −2 | Reicht als Start für Phase 3, dort soll das Netz den Rest im Selbstspiel aufholen |
| schlechter als −2 | Unerwartet. Bitte `models/checkpoints/netz_D/log.csv` schicken, bevor du weiter trainierst |

## 6. Grand

Für den Grand fehlt noch Phase 1. Der Coach hat sich beim Farbspiel bewährt, deshalb reicht hier der Hauptlauf. Hat sich in Schritt 3 das größere Netz gelohnt, zusätzlich `--save-interval 200 --grow 1024x4` anhängen, der Lauf dauert dann 2- bis 3-mal so lange.

```sh
python train_fast.py G main_G --init skat_lstm_G --frames 6000 --lr-decay 2000 --ema 0.999 --coach --amp
python duel.py G main_G:last_ema models/latest --test
```

Danach die Übertragung mit demselben Netz wie beim Farbspiel, eine eigene Auswahl ist nicht nötig:

```sh
python distill.py G netz_G --teacher main_G:last_ema --nets v4 --decisions 2000 --student-games 0.5
python duel.py G netz_G:last main_G:last_ema --deals 200000
```

## 7. Ergebnisse zurückgeben

```sh
mkdir docs/ergebnisse
cp testresults/auswahl_D.csv docs/ergebnisse/
cp testresults/duels.csv docs/ergebnisse/
cp models/checkpoints/auswahl_D/log.csv docs/ergebnisse/log_auswahl_D.csv
cp models/checkpoints/weiter_D/log.csv docs/ergebnisse/log_weiter_D.csv
cp models/checkpoints/gross_D/log.csv docs/ergebnisse/log_gross_D.csv
cp models/checkpoints/netz_D/log.csv docs/ergebnisse/log_netz_D.csv
cp models/checkpoints/main_G/log.csv docs/ergebnisse/log_main_G.csv
cp models/checkpoints/netz_G/log.csv docs/ergebnisse/log_netz_G.csv
git add docs/ergebnisse
git commit -m "Ergebnisse Phase 2"
git push
```

Zwischenstände helfen auch schon, fehlende Dateien einfach weglassen. Die Ergebnisse vom Farbspiel (Schritt 1 bis 5) reichen, um mit Phase 3 zu beginnen, der Grand kann danach laufen. Phase 3 startet mit dem Prompt aus Anhang C des [Verbesserungsplans](VERBESSERUNGSPLAN.md).

## Gut zu wissen

- **`lost points`** ist der wichtigste Wert im Log: Punkte pro Entscheidung, die das neue Netz nach Urteil des Lehrers verschenkt, gemessen an Partien, aus denen es nicht lernt. 0 wäre genau wie der Lehrer. Bei den Gegenspielern sind es Punkte des Alleinspielers. Später sinkt er kaum noch, obwohl das Netz im Duell weiter aufholt: Es spielt dann manchmal anders als der Lehrer, aber nicht schlechter. Entscheidend ist das Duell.
- `error` ist der Abstand der Kartenwerte zum Lehrer, `result` der Abstand zum echten Ergebnis.
- Gespeichert werden gemittelte Gewichte als `net_<Millionen>.pth`. Ein `_ema` gibt es bei den neuen Netzen deshalb nicht.
- Die neuen Netze funktionieren bisher nur in `duel.py` und `compare_nets.py`. API, `test.py` und ONNX folgen in Phase 4. Erweiterte alte Netze (`--grow`) funktionieren überall.
- Lernt ein Netz nicht mehr stabil, wird es ausgelassen, die anderen laufen weiter.
- Das Programm verwendet höchstens 60 % des Grafikspeichers, damit Windows nichts in den RAM auslagert.

## Bei Problemen

| Meldung | Lösung |
|---|---|
| `CUDA out of memory` | `--games 4096`. Kommt der Fehler beim Lernen, zusätzlich `--batch-size 1024` (nur bei einem neuen Lauf) |
| `was started with …, not …` | Beim Fortsetzen wurde eine Option geändert. Den ursprünglichen Befehl verwenden oder einen neuen Namen wählen |
| `already exists, but does not belong to a distillation` | Einen anderen Namen wählen |
| `belongs to the game type` | Farbspiel und Grand verwechselt |
| `The training of … is not stable anymore` | Neuer Lauf mit `--learning-rate 0.0005` |
| Fehler mit `bfloat16` oder `autocast` | `--full-precision` anhängen und mir die Meldung schicken |

# Phase 1 auf dem PC ausführen

Alle Befehle im Hauptordner des Repos ausführen, sie sind unter Windows und Linux gleich. `D` ist das Farbspiel, `G` der Grand. Null folgt später.

Bestehende Ordner werden nur gelesen. Jeder Lauf bekommt einen eigenen Ordner unter `models/checkpoints`.

| Schritt | Rechnet auf | Dauer bei 100.000 Zügen/s |
|---|---|---|
| 1. Benchmark | GPU | rund 5 Minuten |
| 2. Checkpoints mitteln | CPU | rund 5 Minuten je Spielart |
| 3. Kontrolllauf, 0,5 Mrd. Züge | GPU | 1,4 Stunden je Spielart |
| 4. A/B-Test Coach, 1,5 + 2 Mrd. Züge | GPU | 9,7 Stunden je Spielart |
| 5. Hauptlauf, 6 Mrd. Züge | GPU | 16,7 Stunden je Spielart |

Bei 50.000 Zügen/s dauert es doppelt, bei 200.000 halb so lang. Das wirkliche Tempo zeigt Schritt 1. Alle Läufe zusammen brauchen rund 15 GB Speicherplatz.

## 0. Vorbereitung

```sh
git fetch origin
git checkout claude/admiring-ritchie-ekbje6
git pull
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s skatzero/test/unit -t .
```

- Die Versionszeile muss mit `True` enden. Nötig ist PyTorch ab 2.1 mit CUDA.
- Die Tests müssen mit `OK` enden.
- Gebraucht werden `models/checkpoints/skat_lstm_D/model.tar` und `models/checkpoints/skat_lstm_G/model.tar`. Heißen die Ordner anders, die Namen in den Befehlen anpassen.

## 1. Benchmark

```sh
python benchmark.py D
```

Prüft zuerst, ob die Engine auf der GPU dieselben Ergebnisse liefert wie auf der CPU, und misst dann das Tempo.

- **Weiter, wenn** mindestens 50.000 Züge pro Sekunde erreicht werden. Sonst bitte erst `testresults/benchmark.txt` schicken.
- Die Zeile `Fastest` nennt die schnellste Einstellung, zum Beispiel `--games 8192 --amp`. **Diese Werte an alle Trainingsbefehle unten anhängen.**

## 2. Checkpoints mitteln

Glättet das Rauschen der letzten Trainingsschritte, ganz ohne Training. Vor Schritt 3 abschließen, weil davon der Startpunkt abhängt.

```sh
python average_checkpoints.py D skat_lstm_D:17200 --last 10 20 50
python average_checkpoints.py G skat_lstm_G:14630 --last 10 20 50
```

Am Ende steht eine Tabelle. Ist eine Mittelung mindestens 2 Standardfehler besser als `models/latest`, das Ergebnis mit dem ausgegebenen Befehl (`--test`) bestätigen. Bleibt der Vorsprung, in Schritt 3 und 4 diesen Ordner als Start verwenden, zum Beispiel `--init skat_lstm_D_avg20`. Sonst bei `skat_lstm_D` bleiben.

## 3. Kontrolllauf ohne Coach

Zeigt, dass der neue Trainer nichts verschlechtert.

```sh
python train_fast.py D plain_D --init skat_lstm_D --frames 500 --ema 0.999
python duel.py D plain_D:last plain_D:first

python train_fast.py G plain_G --init skat_lstm_G --frames 500 --ema 0.999
python duel.py G plain_G:last plain_G:first
```

**Weiter, wenn** das Duell „no clear difference“ meldet oder die neuere Version stärker ist. Ist der Start klar stärker, bitte stoppen und die Ergebnisse schicken. Ausnahme: Beginnt der Lauf bei einer Mittelung aus Schritt 2, zum Vergleich `plain_D:last_ema` statt `plain_D:last` verwenden.

Strg+C beendet den Lauf nach dem laufenden Schritt und speichert. Derselbe Befehl setzt ihn fort, mit mehr `--frames` wird er länger. Andere Optionen lassen sich nachträglich nicht ändern. Der Name eines Laufs muss auf `_D` oder `_G` enden.

## 4. A/B-Test Coach

Beide Läufe beginnen am selben Punkt und spielen 2 Mrd. Züge. Der Kontrolllauf wird dafür einfach verlängert.

```sh
python train_fast.py D plain_D --init skat_lstm_D --frames 2000 --ema 0.999
python train_fast.py D coach_D --init skat_lstm_D --frames 2000 --ema 0.999 --coach
python duel.py D coach_D:last plain_D:last --deals 200000

python train_fast.py G plain_G --init skat_lstm_G --frames 2000 --ema 0.999
python train_fast.py G coach_G --init skat_lstm_G --frames 2000 --ema 0.999 --coach
python duel.py G coach_G:last plain_G:last --deals 200000
```

- **Coach übernehmen, wenn** er mindestens 2 Standardfehler besser ist. Sonst ohne Coach weitermachen.
- Zum Vergleich nach Zeit: Die Spalte `seconds` in `models/checkpoints/<Lauf>/log.csv` zeigt die Trainingszeit. Braucht der Coach-Lauf mehr als 10 % länger, zusätzlich seinen Stand nach der Trainingszeit von `plain_D` vergleichen, zum Beispiel `coach_D:19000`. Widersprechen sich beide Vergleiche, zählt der nach Zeit.
- Das Duell dauert mit 200.000 Deals rund 6 Minuten und läuft nur auf der CPU.
- Bringen die gemittelten Gewichte (`--ema`) etwas? `python duel.py D plain_D:last_ema plain_D:last`

## 5. Hauptlauf

Startet vom Gewinner aus Schritt 4, die letzten 2 Mrd. Züge mit sinkender Lernrate. Hat der Coach nicht gewonnen: `--init plain_D` und ohne `--coach`.

```sh
python train_fast.py D main_D --init coach_D --frames 6000 --lr-decay 2000 --ema 0.999 --coach
python duel.py D main_D:last models/latest --test

python train_fast.py G main_G --init coach_G --frames 6000 --lr-decay 2000 --ema 0.999 --coach
python duel.py G main_G:last models/latest --test
```

- **Ziel:** Score von mindestens +2 gegen `models/latest`. Zwischenstände ohne `--test` messen, die Test-Deals sind nur für diese letzte Messung.
- Zum Schluss auch die gemittelte Version messen: `python duel.py D main_D:last_ema main_D:last`. Ist sie nicht schlechter, diese übernehmen: Ihre Kartenwerte schwanken weniger, das hilft dem Reizen.

## 6. Ergebnisse zurückgeben

```sh
mkdir docs/ergebnisse
cp testresults/benchmark.txt docs/ergebnisse/
cp testresults/duels.csv docs/ergebnisse/
cp models/checkpoints/plain_D/log.csv docs/ergebnisse/log_plain_D.csv
cp models/checkpoints/coach_D/log.csv docs/ergebnisse/log_coach_D.csv
cp models/checkpoints/main_D/log.csv docs/ergebnisse/log_main_D.csv
cp models/checkpoints/plain_G/log.csv docs/ergebnisse/log_plain_G.csv
cp models/checkpoints/coach_G/log.csv docs/ergebnisse/log_coach_G.csv
cp models/checkpoints/main_G/log.csv docs/ergebnisse/log_main_G.csv
git add docs/ergebnisse
git commit -m "Ergebnisse Phase 1"
git push
```

`cp` funktioniert unter Windows in der PowerShell. Zwischenstände helfen auch schon: Nach Schritt 1 bis 3 lässt sich der Rest gut einschätzen, noch fehlende Dateien einfach weglassen.

Danach startet Phase 2 mit dem zweiten Prompt aus Anhang C des [Verbesserungsplans](VERBESSERUNGSPLAN.md).

## Gut zu wissen

- Der Verlust (`loss_0` bis `loss_2`) ist mit Coach deutlich höher als ohne. Das ist normal, weil dann mehr offene Spiele gespielt werden. Vergleichbar ist nur das Duell.
- `kept` in der Ausgabe zeigt, welchen Anteil der Deals der Coach behält. Am Anfang steht dort 1, später rund 0,5.
- `duel.py` schreibt jedes Ergebnis nach `testresults/duels.csv`. A ist der Kandidat, B der Vergleich. Ein Unterschied zählt ab 2 Standardfehlern.
- Modelle von vor dem 19. September 2024 haben das Drücken nie gelernt. Bei Vergleichen mit ihnen `--discards models/latest` ergänzen.
- `test.py` und `build.py` funktionieren auch mit den neuen Ordnern: `run_testsuite('main_D', <Version>)` und `convert_onnx(0, 555, 'D', '<Version>', folder='main')`.
- Den Ordner eines alten Laufs nicht verschicken: `meta.json` enthält alle Umgebungsvariablen deines PCs. Die neuen Läufe schreiben diese Datei nicht.

## Bei Problemen

| Meldung | Lösung |
|---|---|
| `torch.cuda.is_available()` ist `False` | PyTorch mit CUDA installieren, siehe https://pytorch.org/get-started/locally |
| `The engine calculates different results` | Kein Training starten, `testresults/benchmark.txt` schicken |
| `CUDA out of memory` | `--games` halbieren |
| `belongs to the old trainer` | Der Name des Laufs ist ein alter Ordner. Einen neuen Namen wählen, den alten Ordner bei `--init` angeben |
| `was started with …, not …` | Beim Fortsetzen wurde eine Option geändert oder vergessen. Den ursprünglichen Befehl verwenden, für andere Optionen einen neuen Namen wählen |
| `belongs to the game type` | Farbspiel und Grand verwechselt, zum Beispiel `D` mit `--init skat_lstm_G` |
| `could not be saved` | Speicherplatz schaffen. Das Training läuft weiter, am Ende wird jede Minute neu versucht |
| `contains checkpoints, but no model.tar` | Reste eines gelöschten Laufs. Ordner löschen oder anderen Namen wählen |
| `The training is not stable anymore` | Der letzte Checkpoint ist unverändert. `log.csv` schicken |
| Das Training bremst den PC beim Duell | `duel.py` mit weniger Prozessen starten, zum Beispiel `--processes 6` |

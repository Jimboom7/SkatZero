# SkatZero

[English Readme](README.md)

SkatZero ist eine Reinforcement-Learning-KI für das deutsche Kartenspiel [Skat](https://de.wikipedia.org/wiki/Skat). In diesem Kartenspiel mit drei Spielern spielt ein Spieler gegen zwei kooperierende Gegner, was es zu einem unvollständigen Informationsspiel macht und somit besonders herausfordernd für KIs. Es existieren zwar herkömmliche KI-Algorithmen (z.B. Kermit und Varianten), jedoch erreichen diese noch nicht das Niveau von menschlichen Experten.  

Dieses Projekt verwendet Deep Monte Carlo Reinforcement Learning ohne Vorwissen über die Spielregeln. Das bedeutet, dass es Millionen von Spielen gegen sich selbst spielt – zunächst mit zufälligen Zügen und im Verlauf mit immer strategischerem Spielverhalten. Die Ergebnisse sind vielversprechend: SkatZero ist in der Lage, die herkömmlichen KIs auf dem International Skat Server (ISS) zu schlagen und dort den ersten Platz in der Rangliste zu erreichen. Auch die Zeit zur Ausführung eines Spielzugs ist extrem gering (nur wenige Millisekunden), dank der Nutzung neuronaler Netze.

## Statistiken und Benchmark

SkatZero wurde gegen die aktuell führende KI Kermit sowie gegen die einfache KI XSkat getestet, welche auf klassischen Algorithmen basieren. Das folgende Bild zeigt die Bewertung auf dem [International Skat Server](https://skatgame.net/mburo/iss-ratings.html) nach Tausenden von Spielen:

![Rangliste](img/rating.png)

„SZvsX“ war eine Instanz von SkatZero, die ausschließlich gegen die schwache XSkat-KI spielte. Im Ranglistensystem auf dem ISS führte dies zu einem ersten Platz mit solidem Abstand nach 1000 Spielen. SkatZero bestritt 51 % der Spiele als Alleinspieler und gewann 91 % davon. Die durchschnittliche Seeger-Fabian-Punktzahl pro Spiel betrug 42,5 im Vergleich zu 18,5 bei XSkat.  

„SkatZero“ war eine Instanz, die 10.000 Spiele gegen Kermit spielte, die stärkste KI auf dem ISS. Die durchschnittliche Seeger-Fabian-Punktzahl lag bei 27,1 gegenüber 25,1 bei Kermit. Hier sind die detaillierten Statistiken:

![Statistik vs. Kermit](img/vskermit.png)

SkatZero wurde auch gegen menschliche Spieler auf dem Euroskat-Server getestet. Es wurden 124 Serien gespielt (jeweils 9 bis 36 Spiele), und die durchschnittliche Seeger-Fabian-Punktzahl pro Spiel lag bei 27,52, verglichen mit 22,93 bei den menschlichen Spielern in diesem Format.  
Es ist wichtig zu betonen, dass die KI nur an Tischen im „freien Bereich“ (ohne Geldeinsätze) eingesetzt wurde. Das Spielniveau ist dort niedriger als an Tischen mit echtem Geld. Gegen professionelle Spieler würde SkatZero wahrscheinlich nicht so gut abschneiden, wie diese Statistik vermuten lässt.

![Statistik](img/statistic.png)

## Architektur

### Netzwerkarchitektur

Die Architektur des Projekts basiert auf [DouZero](https://github.com/kwai/DouZero) für das chinesische Kartenspiel Dou Dizhu. Es wurden wesentliche Änderungen an den Features, der Kartenkodierung und der Spiel-Logik vorgenommen, während die Netzwerkarchitektur größtenteils gleich geblieben ist (6-schichtiges MLP, mit dem Spielzustand und der Aktion als Input sowie einer LSTM-Vorverarbeitung der bisherigen Spielzüge).  
Es gibt 3 Modelle pro Spieltyp (Farbspiel, Grand, Null), also müssen insgesamt 9 Modelle trainiert werden. Details zur Netzwerkarchitektur finden sich im [DouZero-Paper](https://arxiv.org/pdf/2106.06135).

#### Features

Die Features unterscheiden sich je nach Spielerrolle (Alleinspieler oder Gegenspieler) sowie Spieltyp. Alle Daten werden als One-Hot-Matrix kodiert.  
Im Allgemeinen sind die Features wie folgt:

**Aktion**:  
- `Karte`  

**Spielzustand**:  
- `Aktuelle Hand`  
- `Hand des Gegners`  
- `Karte 1 im Stich`  
- `Karte 2 im Stich`  
- `Karten im Skat`  
- `Fehlende Karten der anderen Spieler`  
- `Gespielte Karten der anderen Spieler`  
- `Punkte des Alleinspielers`  
- `Punkte der Gegner`  
- `Informationen zur Reizung`  
- `Handspiel?`  

**Spielverlauf**:  
- `Alle gespielten Karten mit zugehörigem Spieler in chronologischer Reihenfolge`  

### Reizarchitektur

Das Reizen war nicht der Fokus der KI, aber es war notwendig, um Spiele auf dem ISS gegen andere KIs zu spielen und die Performance zu evaluieren. Aufgrund der Komplexität des Reizvorgangs wurde dieser nicht in die eigentliche KI integriert. Die KI lernt also nur, welche Karten im Spiel auszuspielen sind. Ein einfacher konventioneller Algorithmus wurde für das Reizen geschrieben, der die erwartete Gewinnwahrscheinlichkeit nutzt, die die KI beim ersten Drücken ausgibt.  
Da die Inferenzzeit sehr gering ist, können alle möglichen Hände (mit allen Skataufnahmen und Drückung von 2 Karten) in akzeptabler Zeit simuliert werden. Das kann für alle 3 Spieltypen erfolgen und dient dazu, die eigene Reizung zu bestimmen.  

Der Reizalgorithmus ist bei weitem nicht perfekt, da er die Reizungen der anderen Spieler kaum berücksichtigt. Eine Idee für die Zukunft wäre, das Reizen in die KI zu integrieren oder eine eigene KI nur fürs Reizen zu trainieren (wie z.B. bei [AlphaDou](https://arxiv.org/abs/2407.10279)).  

Ein weiteres Problem, das durch die Auslagerung des Reizprozesses entsteht, ist die mangelnde Genauigkeit bei der Bestimmung der Gewinner des Reizvorgangs während des KI-Trainings. Ein schneller, konventioneller Algorithmus wird dafür verwendet, liefert aber ungenaue Daten, die nicht immer die reale Situation widerspiegeln – dies behindert den allgemeinen Lernprozess der KI.

## Training

Das Training erfolgte auf einem handelsüblichen PC mit einer RTX 4070 Ti und einem Intel Core i7-12700F. Nur der Lernprozess lief auf der GPU, die Akteure, die die Spiele spielten, liefen parallel auf 16 CPU-Kernen (Prozesse).  
Die Trainingszeit betrug jeweils 500 Stunden für das Farbspiel- und das Grandspiel-Modell. In dieser Zeit spielte jedes dieser Modelle rund 1,5 Milliarden Spiele.  
Das Nullspiel-Modell benötigte aufgrund des einfacheren Spielverlaufs weniger Zeit.

## Abhängigkeiten

- Pytorch

## Nutzung

### API

Die API ist der beste Weg, um mit der KI zu interagieren.
Mit dem folgenden Befehl kann man die Aktion der KI für einen spezifischen Spielstatus erhalten:
```sh
python api.py ARGUMENTS
```

Die Argumente sind in der Datei `api.py` beschrieben. Die letzte Zeile der Ausgabe ist die Entscheidung der KI. Ungültige Argumente werden mit einer Fehlermeldung abgelehnt.

Bei vielen Anfragen lohnt sich der dauerhaft laufende Dienst, da er die Modelle nur einmal laden muss. Er ist nur lokal erreichbar und nimmt dieselben Argumente als Text entgegen (Standard-Port: 8001):
```sh
python api.py SERVER
curl --data "BID CJ,DJ,DA,DK,DQ,D7,C9,HA,HT,HK 0" http://127.0.0.1:8001
```

Bei Farb- und Grandspielen entscheidet in den letzten 4 Stichen eine Endspielsuche zwischen den Karten, die das Netz als (fast) gleichwertig ansieht (`skatzero/evaluation/endgame.py`).

### Training

Mit folgendem Befehl können die Modelle trainiert werden:  

```sh
python train.py
```

Die meisten Parameter in der Datei können in der Regel unverändert bleiben. Lediglich der zu trainierende Spielmodus, sowie die Anzahl der Akteure sollte an die eigene Hardware angepasst werden.

#### Schnelles Training auf der GPU (Farbspiel und Grand)

`train_fast.py` spielt tausende Spiele gleichzeitig auf der GPU, statt eines Spiels pro CPU-Prozess. Netze, Features, Belohnungen und Lernverfahren sind gleich, und beide Trainer können die Checkpoints des anderen fortsetzen. Null braucht weiterhin `train.py`.
```sh
python benchmark.py D
python train_fast.py D mein_lauf_D --init skat_lstm_D --frames 500
```
`benchmark.py` prüft die Engine auf der eigenen GPU und zeigt die schnellsten Einstellungen. `train_fast.py` startet einen neuen Lauf in `models/checkpoints/mein_lauf_D` aus dem Ordner `skat_lstm_D` (oder aus `models/latest`) und trainiert 500 Millionen Züge. Derselbe Befehl setzt einen unterbrochenen Lauf fort. Mit `--coach` werden vor allem noch offene Spiele gespielt (Coach-guided Learning, siehe [DouZero+](https://arxiv.org/abs/2204.02558)). `--grow 1024x4` erweitert die Netze um Residual-Blöcke, die am Anfang nichts bewirken, das Modell startet also gleich stark. Alle Optionen: `python train_fast.py --help`

#### Neue Netze (Farbspiel und Grand)

`distill.py` trainiert Netze mit einem neuen Aufbau: eines für den Alleinspieler und eines für beide Gegenspieler, beide bewerten alle 32 Karten in einem Durchlauf. Sie beginnen mit zufälligen Gewichten und lernen aus den Werten, die ein vorhandenes Modell allen Karten gibt. Mehrere Netze können aus denselben Partien lernen, `compare_nets.py` lässt sie danach im Duell gegen das vorhandene Modell spielen:
```sh
python distill.py D meine_netze_D --teacher models/latest --nets v1 v4 v4-1024x6 --decisions 200
python compare_nets.py D meine_netze_D
```
Die Namen der Netze sind in `skatzero/fast/network.py` erklärt. Bisher funktionieren die neuen Netze nur in `duel.py`, nicht in der API.

Die Befehle für den aktuellen Verbesserungsplan stehen in der [Anleitung zu Phase 2](docs/ANLEITUNG_PHASE2.md), die Läufe davor in der [Anleitung zu Phase 1](docs/ANLEITUNG_PHASE1.md).

### Evaluation

Mit folgendem Befehl können die Modelle evaluiert werden:

```sh
python evaluate.py
```

Dabei lässt man eine bestimmte Modellversion mehrere Spiele gegen ein anderes Modell spielen, um die Performance zu überprüfen.
Um die Modelle festzulegen, die evauliert werden muss die `evaluate.py` Datei bearbeitet werden.

Für Farbspiel und Grand gibt es einen deutlich schnelleren Vergleich, der auch den statistischen Fehler zeigt:
```sh
python duel.py D mein_lauf_D:last models/latest --deals 50000
```
Beide Modelle spielen dieselben Deals als Alleinspieler und als Gegenspieler. Ein Modell ist ein Ordner (`models/latest`), ein Checkpoint (`<Ordner>:<Version>`, `:first` oder `:last`) oder ein Commit (`git:<Commit>`). `--test` ist nur für Endmessungen gedacht, mit diesen Deals sollten keine Versionen ausgewählt werden.

`average_checkpoints.py` mittelt die Gewichte der letzten Checkpoints eines Trainings und vergleicht das Ergebnis mit der besten Version:
```sh
python average_checkpoints.py D skat_lstm_D:17200 --last 10 20 50
```

### Spielen

Mit folgendem Befehl kann lokal gegen das Modell gespielt werden (ohne Reizen), in einem simplen textbasierten Interface:

```sh
python play.py
```
In der `play.py` Datei kann man festlegen, an welcher Position der menschliche Spieler spielt (Standard: Alleinspieler).  

### Tests

Mit folgendem Befehl können Tests ausgeführt werden:

```sh
python test.py
```

Es gibt Testfälle für jeden Spielmodus, von einfachen bis zu komplexen Rätseln.

## Weiterführende Ideen

Es gibt unterschiedliche Wege, um SkatZero zu verbessern. Zum einen kann probiert werden, den Reizalgorithmus mit in die zu trainierende KI aufzunehmen. Dies könnte nicht nur das Reizen selbst verbessern, sondern auch das gesamte Training, da bei der Simulierung von Spielen ein realistischeres Reizverhalten genutzt wird. Alternativ könnte das Reizen als eigenständiges Modell trainiert werden, so wie es in [DouRN: Improving DouZero by Residual Neural Networks](https://arxiv.org/pdf/2403.14102) getan wurde.  
Darüber hinaus wäre ein vielversprechender Ansatz, die Architektur des Modells zu ändern. Es wurden bereits Versuche mit einer CNN Architektur angestellt, da sich die Karten-Features gut in einem dazu passenden Format darstellen lassen (Quasi wie Bilder in deren Verarbeitung CNNs stark sind; mit der Kartenfarbe auf einer Achse und dem Wert auf der anderen). Dies brachte nach kurzen Versuchen keine Verbesserung der Spielstärke, allerdings waren die Ergebnisse auch nicht nennenswert schlechter, sodass weitere Versuche nötig wären. Ein weiteres Modell dass näher untersucht werden könnte wäre ein Transformer.

## Lizenz

Dieses Projekt steht unter der MIT-Lizenz – siehe die LICENSE-Datei für weitere Informationen.
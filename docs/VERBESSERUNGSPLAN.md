# Verbesserungsplan SkatZero

Ziel: deutlich stärkeres **Kartenspiel** nach erneutem Training, bei viel kürzerer Trainingszeit. Basis sind die Paper, die DouZero verbessern, ohne unnötig komplexe Architektur.

Dieses Dokument ist so geschrieben, dass es ohne Vorwissen umgesetzt werden kann. Stand der Analyse: 23.12.2026, Commit `88c9cb4` (Branch `bugfixes`).

## 1. Rahmen

**Entscheidungen des Nutzers**
- Nur Kartenspiel. Das Reizen (`bidding/`) bleibt, wie es ist, muss aber mit neuen Modellen weiter funktionieren (siehe 8.4).
- Training auf dem PC des Nutzers: RTX 4070 Ti (12 GB), i7-12700F. Betriebssystem nicht bekannt, der Code muss unter Windows und Linux laufen (`spawn`, keine CUDA-Tensoren zwischen Prozessen).
- Viele alte Checkpoints und `model.tar` mit Optimizer-Zustand sind vorhanden, aber nur auf diesem PC (`models/checkpoints` ist in `.gitignore`).
- Coach-guided Learning und Opponent Modeling (DouZero+) sollen berücksichtigt werden, soweit sie Sinn ergeben.

**Arbeitsteilung**

| Cloud-Session (Claude) | PC des Nutzers |
|---|---|
| Code, Tests, Mini-Trainingsläufe auf der CPU | GPU-Benchmark, echte Trainingsläufe |
| Hat keine GPU, kein PyTorch vorinstalliert (`pip install torch` nötig), `onnxruntime` und `numpy` sind da | Hat Checkpoints und ISS-Logs (`SKAT_PATH`) |
| Liefert fertige Befehle für den PC | Liefert Ergebnisse als Log/CSV zurück |

Trainingserfolge dürfen nie behauptet werden, solange sie nicht auf dem PC gemessen sind.

Hinweise für die Cloud-Session: `test_data.py` braucht PyTorch. Der Klon ist flach (rund 50 Commits), alte Modellstände wie `git:1764454` liegen am Rand davon. Fehlt einer, hilft `git fetch --unshallow origin`.

**Ausgangsbranch:** `claude/admiring-ritchie-ekbje6` (enthält `bugfixes` plus diesen Plan). `main` ist älter, ihm fehlen die Korrekturen aus `88c9cb4`.

**Stand:** Phase 0 bis 2 sind umgesetzt. Phase 1 ist auf dem PC für das Farbspiel fertig (D.5), für den Grand noch nicht. Die Läufe zu Phase 2 stehen aus, Befehle in der [Anleitung zu Phase 2](ANLEITUNG_PHASE2.md). Ergebnisse und Abweichungen in Anhang D. Die Abschnitte 3.5 und 6 bis 8.1 beschreiben die ursprüngliche Planung.

## 2. Empfehlungen, sortiert nach Mehrwert

| # | Maßnahme | Herkunft | Beleg |
|---|---|---|---|
| 1 | Schnelle Engine: tausende Spiele parallel, Netz auf der GPU | Voraussetzung | Prototyp rund 4-mal schneller auf einem CPU-Kern, mit GPU geschätzt 10- bis 20-mal |
| 2 | Coach-guided Learning: nur offene Deals spielen | DouZero+ | 56 % (Farbe) und 75 % (Grand) der Deals sind beim Geben entschieden |
| 3 | Bestehende Modelle weitertrainieren, am Ende mit sinkender Lernrate | KataGo | Lernkurve war nicht flach (Abschnitt 5.1) |
| 4 | Echtes Residual-Netz, Stärke per Distillation übernehmen | DouZero-ResNet, DouRN, AlphaDou, Kickstarting | 57 % Siege gegen DouZero |
| 5 | Beim Training alle Karten sehen, Gegenspieler als Team | PerfectDou, FPDou, JP-DouZero, VRPO | PerfectDou schlägt DouZero mit einem Zehntel der Daten |
| 6 | Ergebnisverteilung statt einer Zahl vorhersagen | AlphaDou, WagerWin, DouMH, Stop Regressing | Nur Ausgabeschicht. In den Papern nie einzeln belegt, im kleinen Test besser (D.6) |
| 7 | Opponent Modeling als Zusatzausgabe beim Training | DouZero+, GtDou | Kleiner Effekt, fast kostenlos |

## 3. Was man über den bestehenden Code wissen muss

### 3.1 Vergleich mit DouZero
Der Lernkern ist korrekt übernommen: Ziel = Endergebnis für alle Züge (γ = 1), MSE, RMSprop (lr 1e-4, alpha 0,99, eps 1e-5, momentum 0), Grad-Clip 40, T = 100, B = 32 (3.200 Züge pro Update), 50 Puffer, ε = 0,01, LSTM(105→128) plus 5×512-MLP mit der Aktion als Eingabe, Sync der Aktoren nach jedem Update. Es sickern keine verdeckten Karten in die Eingaben.

### 3.2 Netze und Dateien
- 9 Netze: Spielart D (alle Farbspiele, Trumpf wird auf Karo getauscht), G, N mal Position 0 (Alleinspieler), 1 (sitzt nach ihm), 2 (sitzt vor ihm).
- `models/latest/*.pth` und die Checkpoints sind komplett gepickelte `DMCAgent`-Objekte (`agent.net` ist das `DMCNet`).
- `model.tar`: `model_state_dict` und `optimizer_state_dict` (je Liste mit 3 Einträgen), `stats`, `frames`.
- `state_dict`: `fc_layers.{0,2,4,6,8,10}.weight/bias`, `lstm.*`. Eingabereihenfolge der ersten Schicht: LSTM-Ausgabe (128), Features, Aktion (32).
- `frames` zählt die Züge aller drei Positionen zusammen, ein Spiel hat 31 (mit Drücken). 14.630 Mio. sind also rund 470 Mio. Spiele, nicht 1,5 Mrd. wie in der README.
- Beste Versionen laut `build.py`: D 17170/17200/17200, G 14630, N 5130.

### 3.3 Karten- und Feature-Kodierung (muss für alte Netze exakt so bleiben)
- Kartenindex: `Farbposition * 8 + Rang`, Ränge 7 8 9 Q K T A J. Karo ist bei D immer Position 0. Übrige Farben absteigend nach `100*eigene − 10*fremde + (Ass auf der Hand)`, ohne Buben gezählt, Gleichstand in der Reihenfolge D H S C. Buben haben feste Zeilen C S H D in Spalte 7.
- Aktion: One-Hot (32), beim Drücken zwei Einsen. IDs: Karte = Index, Drücken = `(id1+1)*100+id2`.
- Alleinspieler D/G (555): eigene Hand 0, fremde Karten 32, Stichkarte 1 64, Stichkarte 2 96, Skat 128, Fehlfarben links 160, gespielt links 192, Fehlfarben rechts 224, gespielt rechts 256, eigene Augen 288 (121), gegnerische Augen 409 (121), Drücken-Flag 530, Vorhand-Position 531 (3, nur beim Drücken), Gebot links 534 (5), rechts 539 (5), Buben links 544 (5), rechts 549 (5), Handspiel 554. Modelle vor dem 22. September 2024 haben 551 Eingaben: Bis zum 19. September fehlen 530–533, danach stattdessen 526–529 (117–120 gegnerische Augen). `load_net` in `vec_engine.py` erkennt beide Formate.
- Gegenspieler D/G (573): eigene Hand 0, fremde 32, Stichkarten 64/96, Fehlfarben Alleinspieler 128, gespielt Alleinspieler 160, Fehlfarben Partner 192, gespielt Partner 224, letzte Karte Alleinspieler 256, letzte Karte Partner 288, Augen Gegenspieler 320 (121), Augen Alleinspieler 441 (121), Gebot Partner 562 (5), Buben Partner 567 (5), Handspiel 572.
- Historie: (10, 105), Stiche rechtsbündig, je Karte 3 (Spieler) + 32 (Karte). Im laufenden Stich sind fehlende Karten nur mit dem Spieler markiert.
- Null: 314 bzw. 364, siehe `feature_transformations.py`.
- Beim Drücken: 12 eigene, 20 fremde Karten, Skat leer, Augen 0/0, leere Historie, keine Fehlfarben.
- Augen des Alleinspielers enthalten den Skat, außer beim Handspiel. Gegenspieler sehen die Skat-Augen nie, der Skat steckt bei ihnen in „fremde Karten“.

### 3.4 Belohnung
Grundwert b = 10 (D) oder 24 (G), Handspiel h = 0/1. Gewonnen: `(Stufe + h)*b + 50`, Stufe 2 normal, 3 Schneider (ab 90), 4 Schwarz. Verloren: `−2*(Stufe + h)*b − 90` (Schneider bis 30 Augen). Im Training zusätzlich `(Augen − 60)/30`. Gegenspieler erhalten `−Wert/4`. Die 90 enthält die 40 Punkte der Gegenspieler nach Seeger-Fabian.

### 3.5 Gefundene Fehler (Phase 0)

| Stelle | Problem | Lösung |
|---|---|---|
| `skatzero/game/game.py:135-136` | Null-Belohnung der Gegenspieler wird seit `1fe5cab` nicht mehr durch 4 geteilt. Die N-Modelle wurden mit Teilung trainiert (nachgemessen), weiteres Training würde springen | `/ 4` wieder einbauen |
| `skatzero/test/unit/test_game.py` | 3 von 7 Tests schlagen fehl: `setUp` setzt `game.blind_hand` statt `game.round.blind_hand` (und `open_hand`), dazu der Fehler oben | `setUp` anpassen |
| `simulation.py:21`, `trainer.py:222,228`, `build.py:9` | `torch.load` lädt ab PyTorch 2.6 standardmäßig nur Gewichte, die gepickelten Objekte scheitern. `requirements.txt` begrenzt die Version nicht | `weights_only=False` (nur eigene Dateien) |
| `skatzero/game/dealer.py:88` | Verwirft gültige Deals, wenn nicht Spieler 0 das Reizen gewinnt: 4,9 (D), 9,1 (G), 41,2 (N) Mischvorgänge pro Deal, bei Null rund 80 % der Engine-Zeit | Spieler rotieren: Gewinner wird Spieler 0, `starting_player`, Gebote, `is_hand` und Hände mitdrehen. Spieler 0 reizt mit weniger Zufall (`opponent=False`), deshalb Verteilungen vorher/nachher vergleichen |
| `skatzero/env/supervised.py` | Ungetestet, nutzt nur Karo-Spiele, bricht am Listenende ab | Nicht weiterverfolgen |

Weitere Schwächen: Gegenspieler sehen die Reizhöhe des Alleinspielers nicht. 19–25 % der Trainingsdaten sind erzwungene Züge. Die Farbsortierung ist bei Gleichstand nicht eindeutig.

### 3.6 Warum der `resnet`-Branch nichts aussagt
- Keine einzige Residual-Verbindung, trotz des Namens. Nur die Historie lief durch ein 3D-CNN mit BatchNorm, danach dasselbe 5×512-MLP.
- `misc/add_features_to_model.py` legte die 128 LSTM-Eingangsgewichte auf zufällige CNN-Ausgaben.
- Verglichen wurden 1,97 Mrd. gegen 17,2 Mrd. Züge.
- Der Evaluationsfehler (behoben in `88c9cb4`) ließ alle 12 Prozesse dieselben Deals spielen: effektiv rund 830 Deals, also ±4 bis 5 Punkte Unsicherheit (95 %).
- Langsam war er, weil jedes Aktor-Netz einzeln auf der CPU rechnete.

## 4. Was die Paper bringen

Die Werte stammen aus verschiedenen Messungen und sind nur grob vergleichbar. WP = Siegquote, ADP = Punkte pro Spiel. Quellen in Anhang A.

| Paper | Idee | Ergebnis gegen DouZero | Für SkatZero |
|---|---|---|---|
| DouZero+ 2022 | Coach, Opponent Modeling | siehe unten | Coach ja, Opponent Modeling klein |
| DouZero-ResNet | Conv1d-BasicBlocks (80/160/320 Kanäle, je 2 Blöcke), dann 1024-512-256-1 | WP 57,0 %, ADP +0,29, schlägt PerfectDou 52,1 % | Ja |
| DouRN 2023 | Residual-Blöcke **vor** dem MLP | 4 Blöcke 55,8/56,4 %, 6 Blöcke 57,0 %, reiner Austausch des MLP nur 50,3/50,8 %. Unabhängig (DouRD): 52,5/52,7 % | Ja, 4–6 Blöcke |
| AlphaDou 2024 | Siegchance und Punkte getrennt: Q = p·Q_win + (1−p)·Q_loss | WP 59,7 %, ADP +0,43, gegen ResNet 52,2 % | Ja (Ausgabe) |
| PerfectDou 2022 | PPO, Kritiker sieht alle Karten | mit 1e9 Zügen WP 52,4 % gegen DouZero mit 1e10. Ohne Kritiker und Zusatzbelohnung nur 50,9 % gegen DouZero mit 1e9, nur mit Kritiker 73,8 % | Ja, per A/B-Test |
| VRPO 2026 | PPO mit Q-Kritiker (alle Karten), Expected SARSA(λ) | ADP +0,286 ± 0,004 mit 2,65e9 Zügen, 55 h auf 4× RTX 5090 | Alternative |
| FPDou 2026 | Beide Bauern im Training als ein Spieler, abwechselnd trainieren | besser als DouZero und PerfectDou, 3-mal kleineres Netz (nur Abstract) | Ein Netz für beide Gegenspieler |
| JP-DouZero 2023 | Gemeinsamer Q-Wert der Bauern | WP +2,2 Punkte, ADP +0,12 (nur Abstract) | Steckt im Kritiker |
| MDou 2022 | Ein Netz für alle Rollen | gleich stark, 4 CPU-Kerne + 1 GPU, 30 Tage (nur Abstract) | Nur für die Gegenspieler |
| DouRD 2026 | Rollen getrennt modellieren | Bauern mit CBAM 56,6 % statt 51,8 %, Landlord mit Attention schlechter, Self-Attention ohne Gewinn | Rollen trennen, kein Transformer |
| OADMCDou 2024 | Perfect Information mit λ von 1 auf 0 ausblenden, neue Q-Werte auf (1±γ)·alte begrenzen | ADP +0,104 ± 0,041 mit einer GTX 1080 | Begrenzung als optionaler Test |
| WagerWin 2022 | Siegchance × Wert | schneller und stabiler, Endstärke kaum besser | Ausgabe |
| DouMH 2024 | Zusätzliche überwachte Ausgaben | über 60 % bei gleicher Zeit (nur Abstract) | Zusatzausgaben |
| GtDou 2026 | Transformer und Kartenraten | WP 51,2 % | Nein |
| ODMC 2024, RARSMSDou 2023 | Züge vorab einschränken | bis 74,5 % weniger Zeit (zitiert in DouRD), 58,2 % | Nein, nur 7 % der legalen Karten sind gleichwertig |
| GuanZero 2024 | Kooperations-Flags als Eingabe | kein Zahlenwert | Nein |

**DouZero+ im Detail** (Kurven aus dem PDF ausgelesen, 6e5 Updates):

| | DouZeros Endstand erreicht nach | ADP am Ende |
|---|---|---|
| Coach, Landlord / Bauern | 70 % / 54 % der Schritte | +0,08 / +0,23 |
| Opponent Modeling, Landlord / Bauern | 86 % / 75 % | +0,06 / +0,11 |
| Beides | 61 % / 52 % | +0,13 / +0,31 |

Unabhängig nachgemessen (DouRD, Tabelle 6) blieben am Ende nur +0,7 (Bauern) und +1,0 (Landlord) Prozentpunkte. OADMCDou fand mit wenig Rechenzeit gar keinen Vorteil. Der Coach beschleunigt also vor allem.

**Skat-Paper**
- **SkaRL** (Nov. 2026): ein Transformer für alles, PPO, keine Suche. Schlägt SkatZero (Stand `1fe5cab`) um +1,51 ± 0,21 Seeger-Fabian-Punkte pro Spiel. Einzeln getauscht: Reizen +0,67 ± 0,21, Ansage +0,28 ± 0,25, Alleinspiel −0,22 ± 0,28, **Gegenspiel +0,52 ± 0,23**. Tieferes Netz und Suche mit 12 Deals pro Zug halfen nicht. Ein aus ISS-Partien gelerntes Modell (SL10) liegt weit zurück: SkaRL überholt es nach 3.000 Iterationen, SkatZero erst nach rund 10.000.
- **Mixed Canonical League** (Dez. 2026): ein Netz für alle Plätze. Warnung: Der abrupte Wegfall des Lehrers ließ die Leistung sofort einbrechen.

**Weitere Grundlagen**
- Kickstarting: Schüler mit größerem Netz erreicht Zielwerte bis 6,9-mal schneller, übertrifft den Lehrer um 43 %. Der Lehrer muss ausgeblendet werden, ein konstantes Gewicht deckelt die Leistung.
- Reincarnating RL: Abruptes Abschalten des Lehrers führt zum Einbruch, beim Weitertrainieren hilft eine kleinere Lernrate.
- KataGo: Senken der Lernrate brachte +239 (40 Blöcke) und +255 Elo (30 Blöcke). Hilfsziele (Besitz, Punkte) sparen Faktor 1,65, spielspezifische Eingaben 1,55.
- Stop Regressing: Kreuzentropie statt MSE ist bei verrauschten Zielen robuster.
- Big 2 (2026): PPO schlägt Monte Carlo bei sehr kleinem Budget (320.000 Spiele), aktuelles Selbstspiel schlägt einen Checkpoint-Pool.

## 5. Messungen mit den vorhandenen Modellen

Alles auf Deals des Trainings-Dealers, Netze aus `models/onnx`. „±“ ist ein Standardfehler. **Duell-Score** = Ergebnis von A als Alleinspieler gegen B minus umgekehrt, auf denselben Deals (wie `evaluate.py`). Umrechnung: `a/3 + b/6` Seeger-Fabian-Punkte pro Spiel (a = Gewinn als Alleinspieler, b = als Gegenspieler).

### 5.1 Lernkurve: Das Training war nicht ausgereizt

| Ältere Version (Commit) | Rückstand zur neuesten | davon Alleinspiel | davon Gegenspiel |
|---|---|---|---|
| D 9,20 Mrd. (`1764454`) | −13,6 ± 0,7 | −3,7 | −9,9 |
| D 13,57 (`af025d8`) | −4,3 ± 0,7 | −1,3 | −3,0 |
| D 14,69 (`64dd1e3`) | −3,2 ± 0,6 | −0,8 | −2,4 |
| D 16,41 (`28c3d44`) | −0,6 ± 0,6 | +0,2 | −0,8 |
| D 16,95 (`f81950c`) | −1,6 ± 0,6 | −1,3 | −0,3 |
| G 9,98 (`1764454`) | −14,2 ± 0,9 | −4,5 | −9,8 |
| G 10,81 (`af025d8`) | −8,6 ± 0,9 | −2,9 | −5,7 |
| G 11,45 (`64dd1e3`) | −6,6 ± 0,9 | −1,3 | −5,3 |
| G 14,19 (`f81950c`) | −4,2 ± 0,9 | −1,5 | −2,6 |
| G 14,38 (`5f5f02e`) | −0,8 ± 0,8 | +0,2 | −1,0 |

Einschränkung: Zwischen den Ständen wurde auch der Dealer geändert. Gemessen wurde mit den ONNX-Dateien und mit gleicher Drückung für beide Seiten. `duel.py` lädt bei `git:<Commit>` die `.pth`-Dateien, in `28c3d44` und `f81950c` sind das andere Versionen.

### 5.2 Tempo
- Heute: rund 9.600 (D) und 8.100 (G) Züge/s aus 16 Prozessen. Die GPU ist damit rechnerisch unter 5 % ausgelastet.
- Ein Kern, nur Kartenspiel, gleiche Netze: alte Engine 40 (D) / 39 (G) Spiele/s, Prototyp 159 / 163. Regeln plus Features 126.000–142.000 Züge/s, nur Regeln 3,7 Mio.
- Im Prototyp entfallen 96 % der Zeit auf das Netz. Mit GPU sind gerechnet 100.000 Züge/s und mehr realistisch, **gemessen ist das nicht**.
- Geben: 4,6 (D), 8,8 (G), 41,7 ms (N) pro Deal und Kern.

### 5.3 Lernsignal
- Reststreuung des Ergebnisses im ersten Stich: 70–100 Punkte. Beste und zweitbeste Karte liegen im Median nur 1–4 Punkte auseinander.
- Vergleicht man zwei Karten auf demselben Deal, sinkt die Varianz um etwa Faktor 2,3. Das ist die Obergrenze für die Perfect-Information-Baseline.
- Bei strategisch identischen Stellungen (gleichwertige Farben vertauscht) weichen die Kartenwerte um 4–7 Punkte ab. Eine Entscheidung mit mehr als 1 Punkt Unterschied kippt in 4–10 % dieser Fälle.

### 5.4 Coach (je 384 Deals, 23 leicht variierte Partien pro Deal)

| | Farbe | Grand |
|---|---|---|
| Sieger steht praktisch fest (≤ 5 % oder ≥ 95 %) | 56 % | 75 % |
| Siegchance 10–90 % | 40 % | 19 % |
| Filter 10–90 % mit einfachem Coach: behaltene Deals | 45 % | 34 % |
| Anteil offener Deals vorher → nachher | 45 → 80 % | 26 → 52 % |
| Dabei verlorene offene Deals | 20 % | 31 % |
| Bei Filter 30–70 % (wie DouZero+) verlorene offene Deals | 64 % | 67 % |

Der einfache Coach war eine logistische Regression auf die drei Werte der vorhandenen Netze.

### 5.5 Opponent Modeling (Sicht der Gegenspieler, Unsicherheit über die Karten des Alleinspielers in Bit)

| | Farbe | Grand |
|---|---|---|
| Bekannte Fehlfarben und Kartenzahl | 11,81 | 12,09 |
| + typische Alleinspieler-Hand | 9,64 | 10,30 |
| + Spielverlauf und Reizung | 9,25 (−4,0 %) | 9,82 (−4,7 %) |

### 5.6 Schon geprüft, nicht wiederholen

| Idee | Ergebnis |
|---|---|
| Gewichte von 3 weit auseinanderliegenden Checkpoints mitteln | D +0,3 ± 0,5, G 0,0 ± 0,7. Mit vielen dichten Checkpoints noch offen (Phase 0) |
| Ensemble aus 3 Checkpoints | D +0,5 ± 0,5, G +1,6 ± 0,7. Als Lehrer brauchbar |
| Farbsymmetrie zur Spielzeit mitteln | D +0,2 ± 0,3, G −0,7 ± 0,5 |
| Zufallszüge (ε = 1 %) reduzieren | Nur 8–11 % der Varianz, lohnt kaum |
| Gleichwertige Karten zusammenfassen | Nur 7 % der legalen Karten |

## 6. Phase 0: Messlatte und Korrekturen

1. Fehler aus 3.5 beheben, alle Unit-Tests grün.
2. `vec_engine.py` als Standard-Duell ausbauen: mehrere Prozesse, `.pth`-Modelle direkt laden, optional ISS-Deals (`set_dealer_data` in `simulation.py`). 50.000 Deals ergeben rund ±0,3 (D) und ±0,4 (G).
3. Feste Seeds trennen: Entwicklungs-Deals zum Auswählen, Test-Deals nur für die Endmessung.
4. Skript für den PC: Gewichte der letzten 10, 20 und 50 Checkpoints mitteln (`state_dict`) und gegen den besten Stand duellieren. Kostet kein Training.

## 7. Phase 1: Engine und Coach mit dem alten Netz

Neues Paket `skatzero/fast/`, der alte Trainer bleibt unverändert nutzbar.

### 7.1 Engine (`engine.py`)
- `VecGames` aus `skatzero/evaluation/vec_engine.py` auf PyTorch-Tensoren übertragen, lauffähig auf `cpu` und `cuda`.
- Ergänzen: Drücken (66 Paare, Zustand siehe 3.3), Trainingsbelohnung, später Null (Spielende beim ersten Stich des Alleinspielers, Rangfolge 7 8 9 T J Q K A, Ouvert-Karten).
- **Test:** Züge, Features, Historie und Ergebnis bitgenau gleich zu `VecGames` und `SkatEnv`.

### 7.2 Deals (`deals.py`)
- Hintergrundprozesse nutzen den vorhandenen `Dealer` und liefern Deals **vor** dem Drücken: 12/10/10 Karten (beim Handspiel 10/10/10 + Skat), Vorhand, Handspiel, Gebote, Buben.
- Bei 100.000 Zügen/s werden rund 3.200 Spiele/s gebraucht, mit Coach zwei- bis dreimal so viele Deals. Deshalb zuerst die Rotation aus 3.5. Reicht das nicht: Vorrat auf der Platte (rund 20 Mio. Deals) und Deals mehrfach verwenden.

### 7.3 Trainer (`trainer.py`, Einstieg `train_fast.py`)
- Ein Prozess: 4.096–8.192 Spiele im Gleichschritt spielen, danach auf diesen Zügen lernen, wiederholen.
- Erst alles wie bisher (RMSprop, lr 1e-4, 3.200 pro Update, ε = 1 %, Belohnung), nur erzwungene Züge weglassen. Start von `model.tar` samt Optimizer und `frames`.
- Speichert `model.tar` und `.pth` im alten Format, damit `evaluate.py`, `test.py` und `build.py` weiter funktionieren.
- Zuschaltbar: Lernrate per Cosinus von 1e-4 auf 1e-5, EMA der Gewichte (0,999), Mixed Precision, `torch.compile` (unter Windows optional).
- `benchmark.py` misst auf dem PC Züge/s, getrennt nach Regeln, Features, Netz und Lernen.

### 7.4 Coach (`coach.py`)
- Kleines Netz: alle Karten vor dem Drücken (Alleinspieler, links, rechts, Skat beim Handspiel je 32), Vorhand (3), Handspiel (1), dann 3 Schichten à 256, Ausgabe P(Alleinspieler gewinnt). Verlust: BCE mit dem Spielergebnis, Adam 1e-4 (wie im DouZero+-Code). Es darf aus allen Spielen lernen, weil der Filter nur von seinen Eingaben abhängt.
- Gespielt wird nur bei β ≤ P ≤ 1−β. β startet bei 0 und steigt auf **0,1**. DouZero+ geht bis 0,3, das kostet bei Skat zwei Drittel der offenen Deals.
- **Kalibrierung schützen**, weil das Reizen die Modellwerte nutzt:
  - rund 25 % der Deals bleiben ungefiltert,
  - Drück-Entscheidungen werden nur aus ungefilterten Deals gelernt,
  - Handspiele werden nie gefiltert (`Bidder.get_blind_hand_values` nutzt Werte aus dem ersten Stich).
- Warum das zulässig ist: Entschiedene Deals ändern die Reihenfolge der Karten nicht, sie fügen nur Rauschen hinzu. Die absoluten Werte verschieben sich aber.

### 7.5 Läufe auf dem PC

| Schritt | Umfang | Abnahme |
|---|---|---|
| Benchmark | Minuten | ≥ 50.000 Züge/s, sonst CPU-Variante mit mehreren Prozessen und Zeitplan anpassen |
| Kontrolle | 0,5 Mrd. Züge ohne Coach | Nicht schwächer als der Startpunkt |
| A/B Coach | je 2 Mrd. Züge mit/ohne, gleicher Start | Coach übernehmen, wenn der Vorsprung ≥ 2 Standardfehler ist, verglichen nach Zügen und nach Zeit |
| Hauptlauf | rund 8 Mrd. Züge je D und G, die letzten 2 Mrd. mit sinkender Lernrate | Duell-Score ≥ +2 |

Bei 100.000 Zügen/s dauern 8 Mrd. rund 22 Stunden, mit dem alten Trainer 230–270.

## 8. Phasen 2 bis 4

### 8.1 Phase 2: Netz auswählen und Stärke übertragen
- **Aufbau:** je Spielart ein Netz für den Alleinspieler und **eines für beide Gegenspieler** (Positions-Flag). Alle 32 Karten in einem Durchlauf bewerten, illegale maskieren. Drücken als zwei Einzelentscheidungen nacheinander.
- **Eingaben zusätzlich:** Reizhöhe des Alleinspielers als nötige Spielstufe (Gebot / Grundwert der echten Trumpffarbe), wer den Stich gerade hat, Augen im Stich, höchste verbliebene Karte je Farbe, eindeutige Farbsortierung bei Gleichstand. Die API braucht dafür ein optionales Argument.
- **Ausgaben je Karte:** 6 Ergebnisklassen (Eigenschwarz, Eigenschneider, verloren, gewonnen, Schneider, Schwarz) und erwartete Augen. Kartenwert = Summe Wahrscheinlichkeit × Belohnung + Augen/30.
- **Zusatzausgaben nur im Training:** Verteilung der verdeckten Karten, welche Seite jede Karte bekommt (Gewicht je 0,1).
- **Kandidaten:** V0 altes Netz (Vergleich), V1 LSTM plus 4–6 Residual-Blöcke (LayerNorm, 512–1024 breit), V2 wie V1, aber Historie pro Karte (Stich, Position, Spieler) statt LSTM, V3 wie V2 mit CBAM nur für die Gegenspieler. Kein BatchNorm, kein Transformer.
- **Offline-Auswahl:** einmalig 10–20 Mio. Partien der besten Modelle erzeugen (kompakt: Kartenverteilung + 30 Züge). Alle Kandidaten gleich lang trainieren, auf zurückgehaltenen Partien vergleichen: Vorhersagefehler, Abweichung vom Lehrer, Züge/s.
- **Distillation:** Lehrer = bestes Modell oder Mittel aus 3–5 Checkpoints. Verlust: Huber auf die Kartenwerte aller legalen Karten + KL der Softmax-Verteilungen (Temperatur rund 2 Punkte, Gegenspieler 0,5) + Kreuzentropie auf das echte Ergebnis. Am Ende auch Stellungen aus Partien des Schülers.
- **Abnahme:** höchstens 0,5 Punkte schwächer als der Lehrer (50.000 Deals).

**Hinweise aus der Prüfung vom 28.12.2026** (Messwerte und Belege in D.6). Sie ergänzen die Punkte oben und ersetzen sie nicht, alle Varianten werden ausprobiert:
- **Ausgaben:** Die 6 Klassen sind in den Papern nicht einzeln belegt, im kleinen Test aber besser. Deshalb im selben Netz gegen eine einzelne Zahl vergleichen, für beide die Lernrate abstimmen.
- **Drücken:** Zwei Varianten vergleichen.
  - *Zwei Schritte (wie oben):* Der zweite Schritt muss die erste gedrückte Karte als Eingabe sehen, dann verursachen lokale Maxima keinen Verlust. Beide Karten nie unabhängig voneinander bewerten. Bei der Distillation ist das Ziel für die erste Karte der beste Lehrer-Wert über alle Partner. So entfällt die Phase, in der die zweite Karte noch zufällig ist.
  - *66 Paare gemeinsam:* Das große Netz rechnet einmal pro Hand, eine kleine Ausgabeschicht bewertet die Paare.
- **Eingaben:** Einzeln zuschalten, damit der Nutzen messbar ist. Zuerst Reizhöhe (heute fehlt sie den Gegenspielern ganz) und wer den Stich hat (half den Gegenspielern im Test), danach Augen im Stich und höchste verbliebene Karte (im Test kein klarer Nutzen). Bei der Farbsortierung ist nur ein kleiner Effekt zu erwarten.

**Umgesetzt am 29.12.2026.** Abweichungen und Messwerte in D.7, Befehle für den PC in der [Anleitung zu Phase 2](ANLEITUNG_PHASE2.md).

### 8.2 Phase 3: Selbstspiel mit dem neuen Netz
- Deep Monte Carlo plus Coach. AdamW 3e-4 auf 1e-5, Lehrer-Gewicht linear über 1–2 Mrd. Züge auf 0.
- **A/B-Test Perfect-Information-Baseline:** Ein Hilfsnetz V(h) sieht alle Karten und sagt das Ergebnis vorher (nur im Training). Das Spielnetz liefert zusätzlich einen Vorteil A(s, a), trainiert auf `R − V(h)`, gespielt wird die Karte mit dem höchsten A. Unverzerrt, weil der Spieler nur s kennt: `E[R − V(h) | s, a] = Q(s, a) − E[V(h) | s]`, und der zweite Term hängt nicht von a ab. Für V(h) den Stand vor dem Update verwenden. Dieser Zuschnitt auf Deep Monte Carlo ist eine eigene Übertragung von PerfectDou und so nicht veröffentlicht.
- **Falls das nicht reicht: VRPO.** Kritiker Q(s, a) mit allen Karten, `V = Σ π(a|s) Q(s,a)`, `δ = r + V(s') − Q(s,a)`, Vorteil `Q(s,a) − V(s) + Σ λ^k δ`, Kritikerziel `Q(s,a) + Σ λ^k δ`, λ = 0,95, γ = 1, PPO-Clip, KL zur Gleichverteilung, 4 Epochen, 4 Minibatches. Das Paper zeigt, dass der Vorteil gegenüber GAE bei fast deterministischer Spielweise schrumpft.
- Weitere optionale Tests: Update-Begrenzung (OADMCDou), eine Seite einfrieren und die andere trainieren (FPDou, sinnvoll für das Gegenspiel).
- Hauptlauf rund 8 Mrd. Züge je Spielart. **Ziel:** Duell-Score ≥ +6 gegen die heutigen Modelle (z. B. +2 allein, +4 gegen), rund +1,3 Punkte pro Spiel.

**Hinweise aus Phase 2** (Messwerte in D.7). Sie ergänzen die Punkte oben:
- **Zwei mögliche Startpunkte:** das neue Netz aus der Übertragung oder das erweiterte alte Netz (`--grow`), das am Anfang nichts verliert und im vorhandenen Trainer läuft.
- Einzelne Selbstspiel-Läufe von null schwanken um bis zu 15 Punkte. Varianten deshalb ab dem übertragenen Netz oder mit mehreren Läufen vergleichen.
- Im Selbstspiel von null war das neue Netz nur als Alleinspieler besser. Das Gegenspiel immer einzeln auswerten.

### 8.3 Zeitrahmen
Mit allen Tests rund 150 Stunden für D und G zusammen bei 100.000 Zügen/s, bei 50.000 rund 300. Bisher waren es 1.000. Null (rund 6 % der Spiele) zuletzt.

### 8.4 Phase 4: Übernahme
- `build.py` (ONNX), `api.py`, `deep_agent.py`: Kartenwerte in der alten Skala liefern (Gegenspieler `/4`).
- Neu messen: `bidding/data/*` (mit `bidding/analyseOutcomes.py`), `NULL_CALIBRATION` in `bidding/bidder.py`, `MARGIN_SOLOPLAYER`/`MARGIN_OPPONENT` in `endgame.py`.
- Vergleich im ganzen Spiel inklusive Reizen, gespiegelt wie bei SkaRL: jeder Deal mit A allein gegen 2×B und umgekehrt, auf allen drei Plätzen.

## 9. Bewusst nicht empfohlen

- Supervised Learning mit ISS-Partien: Die eigenen Modelle sind der bessere Lehrer.
- Transformer, Suche zur Spielzeit, nur ein größeres Netz.
- PPO von null: verschenkt die vorhandene Stärke.
- Eigene Netze für Kartenraten oder Vorauswahl von Karten.

## 10. Regeln für die Umsetzung

- Erst Tests gegen die alte Engine, dann Tempo. Bitgenaue Gleichheit ist Pflicht, solange alte Netze benutzt werden.
- Pro A/B-Test nur eine Änderung. Verbesserung zählt erst ab 2 Standardfehlern auf den Entwicklungs-Deals, endgültig auf den Test-Deals.
- Immer gegen dieselben festen Gegner messen (heutige Modelle), nicht nur gegen den Vorgänger.
- Bestehende Einstiegspunkte (`train.py`, `evaluate.py`, `test.py`, `api.py`) lauffähig halten.
- Stil des Repos: kurze englische Kommentare, einfache Funktionen, README in beiden Sprachen pflegen.
- Diese Datei fortschreiben: Ergebnisse und Entscheidungen in Anhang D eintragen.

## Anhang A: Quellen

Direkt lesbar über den Link, wenn nicht anders vermerkt. PDFs lädt der `web-fetch`-Agent herunter und nennt den lokalen Pfad, danach mit `Read` öffnen. **P** = in dieser Analyse als PDF gelesen.

| Paper | Link |
|---|---|
| DouZero | https://arxiv.org/abs/2106.06135 , Code https://github.com/kwai/DouZero |
| DouZero+ **P** | https://arxiv.org/pdf/2204.02558 , Code https://github.com/submit-paper/Doudizhu (Coach in `coach_netwrok/dmc/`, Opponent Modeling in `oppo_modeling/`) |
| Full DouZero+ | https://ieeexplore.ieee.org/document/10197166 (nur Abstract) |
| DouZero-ResNet | https://github.com/Vincentzyx/Douzero_Resnet (`douzero/dmc/models.py`) |
| DouRN | https://arxiv.org/abs/2403.14102 |
| AlphaDou | https://arxiv.org/abs/2407.10279 , Code https://github.com/RuBP17/AlphaDou |
| PerfectDou | https://arxiv.org/abs/2203.16406 , Vergleichstabelle https://github.com/godmoves/perfectdou |
| VRPO **P** (S. 1–11 gelesen, Anhang mit Hyperparametern S. 12–38 noch nicht) | https://arxiv.org/pdf/2605.19235 |
| FPDou | https://openreview.net/forum?id=SLGJSecXSw (sperrt automatische Abrufe, im Browser lesbar) |
| JP-DouZero | https://ieeexplore.ieee.org/document/10415578 (nur Abstract) |
| MDou | https://doi.org/10.1109/TG.2022.3223926 (nur Abstract) |
| RARSMSDou | https://doi.org/10.1109/TETCI.2023.3303251 (nur Abstract) |
| WagerWin | https://doi.org/10.1109/TG.2022.3226526 (nur Abstract) |
| DouMH | https://doi.org/10.1145/3703187.3703237 (nur Abstract) |
| DouRD **P** | https://wydawnictwo.pan.pl/index.php/bpasts/article/download/1342/998/4919 |
| OADMCDou | https://www.ijcai.org/proceedings/2024/0660.pdf , Text https://ijcai.org/proceedings/2024/660.md |
| GtDou | https://doi.org/10.1109/gaiis69281.2026.11519303 (nur Abstract) |
| ODMC | https://doi.org/10.1016/j.asoc.2024.111545 (nur über DouRD zitiert) |
| CAPRE_DMC (Bauern-Kooperation) | https://doi.org/10.1016/j.asoc.2025.113823 (gesperrt, nicht gelesen) |
| Übersichtsarbeit DouDizhu 2026 | https://doi.org/10.36227/techrxiv.177281409.97588134/v1 (gesperrt, nicht gelesen) |
| GuanZero, DanZero+ | https://arxiv.org/abs/2402.13582 , https://arxiv.org/abs/2312.02561 |
| SkaRL **P** | https://zenodo.org/api/records/24393692/files/SkaRL.pdf/content (DOI 10.5281/zenodo.24393692) |
| Mixed Canonical League Play for Skat | https://arxiv.org/abs/2612.10070 |
| Kickstarting, Reincarnating RL | https://arxiv.org/abs/1803.03835 , https://arxiv.org/abs/2206.01626 |
| Stop Regressing | https://arxiv.org/abs/2403.03950 |
| KataGo | https://arxiv.org/abs/1902.10565 , https://github.com/lightvector/KataGo/blob/master/TrainingHistory.md |
| Big 2 Selbstspiel | https://arxiv.org/abs/2605.28863 |
| Kritiker mit Zusatzwissen (Theorie) | https://arxiv.org/abs/2105.11674 |

## Anhang B: Arbeitspakete und Abhängigkeiten

| Paket | Inhalt | Braucht |
|---|---|---|
| A1 | Fehler aus 3.5 (ohne Dealer), Tests grün | – |
| A2 | Dealer-Rotation mit Verteilungsvergleich | – |
| A3 | Duell ausbauen, Skript zum Mitteln der Checkpoints | – |
| B1 | Torch-Engine mit Drücken, Gleichheitstests | – |
| B2 | Deal-Prozesse | A2 |
| B3 | Trainer im alten Format, Benchmark | B1, B2 |
| B4 | Coach mit Filter- und Kalibrierungsregeln | B3 |
| B5 | Mini-Lauf auf der CPU: Fortsetzen, Speichern, Laden, Verlust sinkt | B3, B4 |
| B6 | Anleitung und Befehle für den PC | B5 |
| C | Phase 2, erst nach den Ergebnissen vom PC | B6 |

A1–A3 und B1 können parallel laufen. Die erste Umsetzungs-Session endet nach B6.

## Anhang C: Start-Prompts

**Session 1 (Phase 0 und 1)**

```
ultracode: Setze Phase 0 und Phase 1 aus docs/VERBESSERUNGSPLAN.md um (Pakete A1 bis B6). Lies zuerst den ganzen Plan, er enthält alle nötigen Infos.

Basis ist der Branch claude/admiring-ritchie-ekbje6, nicht main. Installiere PyTorch (CPU) zum Testen. Bearbeite unabhängige Pakete parallel und lass jedes Paket von einem zweiten Agenten kritisch prüfen, der versucht, Fehler nachzuweisen.

Pflicht: Die neue Engine stimmt bei legalen Karten, Features, Historie und Ergebnissen bitgenau mit SkatEnv und vec_engine.py überein. Alle Unit-Tests sind grün, die alten Einstiegspunkte laufen weiter. Behaupte keine Trainingserfolge, die GPU-Läufe mache ich auf meinem PC.

Fertig bist du, wenn ich nur noch Befehle ausführen muss: Benchmark, Checkpoint-Mittelung, Kontrolllauf, A/B-Test Coach, Hauptlauf. Trage den Stand in Anhang D ein, committe in sinnvollen Schritten und pushe. Fasse am Ende kurz zusammen, was ich starten soll und welche Ergebnisse du von mir brauchst.
```

**Session 2 (Phase 2), nach den Läufen auf dem PC**

```
ultracode: Setze Phase 2 aus docs/VERBESSERUNGSPLAN.md um. Meine Ergebnisse aus Phase 1 stehen in Anhang D. Gleiche Regeln wie in Abschnitt 10.
```

**Session 3 (Phase 3), nach den Läufen auf dem PC**

```
ultracode: Setze Phase 3 aus docs/VERBESSERUNGSPLAN.md um. Meine Ergebnisse aus Phase 2 liegen in docs/ergebnisse, die Umsetzung von Phase 2 steht in D.7. Trage die Ergebnisse zuerst in Anhang D ein und entscheide danach, mit welchem Netz es weitergeht (neues Netz oder erweitertes altes Netz). Gleiche Regeln wie in Abschnitt 10.
```

## Anhang D: Verlauf

| Datum | Ergebnis |
|---|---|
| 23.12.2026 | Analyse, Plan und Engine-Prototyp |
| 23.12.2026 | Phase 0 und 1 umgesetzt (A1 bis B6), jedes Paket von einem zweiten Agenten geprüft. Nächster Schritt: Läufe auf dem PC nach der [Anleitung](ANLEITUNG_PHASE1.md) |
| 28.12.2026 | Läufe auf dem PC für D fertig (D.5). Ausgaben, Drücken und Eingaben aus 8.1 geprüft (D.6) |
| 29.12.2026 | Phase 2 umgesetzt, Code von einem zweiten Agenten geprüft. In der Cloud im Kleinen erprobt (D.7): Das neue Netz kommt für das Farbspiel nach 30 Mio. Entscheidungen auf −1,5 ± 0,6 an `models/latest` heran. Nächster Schritt: Läufe auf dem PC nach der [Anleitung zu Phase 2](ANLEITUNG_PHASE2.md) |

### D.1 Was es jetzt gibt

| Paket | Dateien |
|---|---|
| A1 | Fehler aus 3.5 behoben. Zusätzlich: Der alte Trainer endet jetzt von selbst und bei Strg+C, `model.tar` kann beim Speichern nicht mehr zerstört werden, `build.py` läuft ohne Zusatzpakete |
| A2 | `skatzero/game/utils.py`, `dealer.py`: 4,3-mal schneller bei identischen Deals |
| A3 | `duel.py`, `average_checkpoints.py`, Drücken in `skatzero/evaluation/vec_engine.py` |
| B1 | `skatzero/fast/engine.py` |
| B2 | `skatzero/fast/deals.py` |
| B3 | `skatzero/fast/trainer.py`, `train_fast.py`, `benchmark.py` |
| B4 | `skatzero/fast/coach.py`, Schalter `--coach` |
| B6 | [Anleitung für den PC](ANLEITUNG_PHASE1.md), README |

### D.2 Abweichungen vom Plan

- **Dealer nicht rotiert:** Die Zeit ging nicht beim Mischen verloren, sondern zu 75 % in der Null-Bewertung. Mit Nachschlagetabellen ist der alte Dealer 4,3-mal schneller und liefert für denselben Seed dieselben Deals wie vorher. Alle Messungen aus Abschnitt 5 bleiben damit wiederholbar.
- **Deals ohne Hintergrundprozesse:** `deals.py` rechnet das Reizen für tausende Kartenverteilungen gleichzeitig auf der GPU, dort steckt auch die Rotation. Die Verteilung ist exakt die alte, weil jede der drei Hände einmal mit frischem Zufall als Alleinspieler geprüft wird und alle gültigen Deals verwendet werden. Ein Vorrat auf der Platte ist nicht nötig.
- **Coach lernt mit 1e-3 statt 1e-4:** Mit dem Wert aus DouZero+ filterte er nach 131.000 Farbspielen noch keinen Deal, mit 1e-3 schon ein Drittel. Auch nach fünf Durchgängen war 1e-3 noch leicht besser (Verlust 0,32 statt 0,35 beim Grand).
- **Mixed Precision nur beim Selbstspiel und mit float16:** Die Kartenwahl verliert dadurch im Mittel 0,0003 Punkte pro Entscheidung, mit bfloat16 wären es 0,01.
- **Duell mit eigener Drückung:** Jedes Modell drückt selbst, weil das zur Spielstärke gehört. Tabelle 5.1 wurde mit gleicher Drückung gemessen (`--discards models/latest`).
- **Einige erzwungene Karten werden doch gelernt** (3 % mehr Daten): Das Reizen nutzt beim Handspiel Werte aus dem ersten Stich, die API vergleicht im vorletzten Stich mit dem Wert der letzten Karte.
- **Weniger Läufe:** Der Kontrolllauf wird zum A/B-Lauf ohne Coach verlängert, der Hauptlauf startet vom Gewinner. Das spart rund 2,5 Mrd. Züge je Spielart.

### D.3 Messungen auf der CPU der Cloud-Session

| Messung | Ergebnis |
|---|---|
| Engine gegen `SkatEnv` (24.000 Spiele) und `VecGames` (50.000 Spiele) | keine Abweichung bei Karten, Features, Historie und Ergebnissen, auch bei konstruierten Extremfällen |
| Dealer, Deals pro Sekunde und Kern (D / G / N) | vorher 354 / 197 / 25, jetzt 1.516 / 867 / 116, `deals.py` 32.500 / 18.900 / 3.460 |
| `deals.py` gegen Dealer | 138.600 Kartenverteilungen mit denselben Zufallszahlen: keine Abweichung. Häufigkeiten über 1,24 Mio. Deals innerhalb der statistischen Schwankung |
| Duell, Spiele pro Sekunde und Kern (D / G) | vorher 113 / 82, jetzt 178 / 131 |
| Tabelle 5.1 wiederholt (`1764454`, je 10.000 Deals) | D −12,95 ± 0,80, G −13,80 ± 1,02 |
| Coach nach 3 Durchgängen (D: 146.000, G: 111.000 Partien) | D behält 44 % der Deals und verliert 13 % der offenen, G 46 % und 7 % (je 300 Deals) |
| Trainingsdaten und Lernschritt gegen den alten Trainer | gleich, bis auf die weggelassenen erzwungenen Züge |
| Wechsel alter → neuer → alter Trainer mit `model.tar` | funktioniert samt Optimizer |
| Training mit zufälligen Gewichten (Farbe, 2 Mio. Züge, Batch 256) | Verlust des Alleinspielers von 10.400 auf 5.800, Duell gegen den eigenen Start +58,5 ± 2,2 |
| Weitertrainieren von `models/latest` (Farbe, 3 Mio. Züge) | +1,2 ± 0,5 gegen den Start (15.000 Deals), also nicht schlechter. Für eine Aussage über Fortschritt viel zu kurz |
| Weitertrainieren von `models/latest` mit Coach (Grand, 5 Mio. Züge) | +0,5 ± 0,8 gegen den Start (12.000 Deals), also nicht schlechter. Der Filter behält am Ende 46 % der Deals |
| Mit gegen ohne Coach nach je 3 Mio. Zügen (Farbe, 15.000 Deals) | −0,1 ± 0,5, also kein Unterschied. Auch dafür sind die Läufe viel zu kurz, es zeigt nur, dass der Coach nichts beschädigt |

Die Tests laufen mit PyTorch 2.16 und 2.1.2 (Version, mit der die Modelle exportiert wurden) und mit dem Windows-Python unter Wine. Der GPU-Code lief auf einem simulierten CUDA-Gerät, das gemischte Geräte erkennt.

**Nicht geprüft:** echte GPU, echtes Windows, Läufe über Stunden, das ISS-Log und die alten Checkpoints des Nutzers. **Eine höhere Spielstärke ist noch nicht gemessen.**

### D.4 Funde, die man kennen sollte

- **Absolute Kartenwerte schwanken von Checkpoint zu Checkpoint.** Der mittlere Wert der besten Drückung änderte sich in den CPU-Läufen um bis zu 5 Punkte, mit und ohne Coach. Mit gemittelten Gewichten (`--ema`, gemessen im Grand-Lauf) blieb er innerhalb von 1 Punkt um den Startwert. Das Duell zeigt das nicht, für das Reizen ist es wichtig, weil es mit festen Schwellen arbeitet. Bei gleicher Spielstärke also die gemittelte Version übernehmen.
- **Alleinspieler-Netze mit 551 Eingaben gibt es in zwei Formaten** (siehe 3.3). Beim Mitteln und in Duellen wird das jetzt erkannt.
- **Null weitertrainieren:** Wurde Null nach Juni 2025 (`1fe5cab`) trainiert, enthält dieser `model.tar` die ungeteilte Belohnung. Prüfen in der letzten Zeile von `logs.csv`: `mean_episode_return_0 / mean_episode_return_1` muss bei −4 liegen, nicht bei −1.
- **Der Coach achtet nur auf Sieg oder Niederlage.** In 84–87 % der aussortierten sicheren Siege ist Schneider noch offen. Rechnerisch sind aber auch mit Coach noch 40 % (Farbe) und 55 % (Grand) der gespielten Deals entschieden, und das Duell zählt Schneider mit. Schneidet der Coach im A/B-Test schlecht ab, ist das der erste Verdacht.
- **Neue Zufallszahl in `dealer.py`:** Dann muss `deals.py` angepasst werden, `test_deals.py` schlägt absichtlich fehl.

### D.5 Ergebnisse vom PC

Noch offen. Die Dateien landen in `docs/ergebnisse` (Schritt 6 der Anleitung), hier kommt die Zusammenfassung hin.

| Schritt | D | G |
|---|---|---|
| Benchmark (Züge/s, Einstellung) | 302.000, `--games 16384 --amp` (RTX 4070 Ti, 27.12.2026) | |
| Beste Mittelung (N, Score) | N = 10: +1,55 ± 0,27 (Entwicklungs-Deals), auf Test-Deals nur +0,42 ± 0,27, nicht bestätigt. Start bleibt `skat_lstm_D` | |
| Kontrolllauf gegen Start | +1,04 ± 0,32, mit `--ema` +1,67 ± 0,31 (je 50.000 Entwicklungs-Deals). 500 Mio. Züge in 33 Minuten mit `--games 8192`. Mit 16384 lief der Grafikspeicher voll, Tempo nur noch 40.000 Züge/s | |
| Coach gegen ohne Coach nach 2 Mrd. Zügen | **+1,54 ± 0,16**, mit `--ema` +1,43 ± 0,16 (je 200.000 Entwicklungs-Deals). Coach wird übernommen | |
| Hauptlauf gegen `models/latest` (`--test`) | **+6,37 ± 0,24**, mit `--ema` +6,36 ± 0,24 (je 100.000 Test-Deals, 4 Mrd. Züge) | |

**A/B-Test Coach (D, 28.12.2026).** Beide Läufe mit gleichem Start, 2 Mrd. Zügen und `--games 8192`, Trainingszeit 7.588 s ohne und 7.673 s mit Coach.

| Gegen `models/latest` (je 50.000 Entwicklungs-Deals) | Score | als Alleinspieler | als Gegenspieler |
|---|---|---|---|
| `plain_D:19200` | +2,25 ± 0,33 | +0,82 | +1,43 |
| `plain_D:19200_ema` | +3,11 ± 0,32 | +1,05 | +2,06 |
| `coach_D:19200` | +3,33 ± 0,33 | +0,63 | +2,70 |
| `coach_D:19200_ema` | +4,29 ± 0,33 | +1,01 | +3,28 |

- Der Vorsprung des Coachs kommt nur aus dem Gegenspiel (+1,51 ± 0,15), das Alleinspiel ist gleich stark (+0,04 ± 0,14).
- Verdacht zum Schneider (D.4) bestätigt, aber klein: Mit Coach gewinnt der Alleinspieler seltener mit Schneider (26,6 statt 28,4 %), und die Gegenspieler lassen ihn öfter zu (29,9 statt 28,4 %). Das kostet zusammen 0,24 ± 0,04, die zusätzlichen Siege bringen +1,78 ± 0,50 (20.000 eigene Deals, `_ema`).
- Kartenwerte bleiben kalibriert: Vorhersage beim Drücken minus Ergebnis im Selbstspiel +0,42 ± 0,52 mit und −0,16 ± 0,52 ohne Coach (`_ema`). Gegenüber `models/latest` liegen die Werte im Mittel um 2,8 (mit) und 1,2 Punkte (ohne) niedriger, das Reizen muss also wie in 8.4 geplant geprüft werden.

**Hauptlauf (D, 28.12.2026).** `main_D` ab `coach_D`, 4 statt 6 Mrd. Züge, die letzten 2 Mrd. mit sinkender Lernrate.

| Duell | Score | als Alleinspieler | als Gegenspieler |
|---|---|---|---|
| `main_D:23200` gegen `models/latest` (100.000 Test-Deals) | **+6,37 ± 0,24** | +1,86 ± 0,21 | +4,51 ± 0,22 |
| `main_D:23200_ema` gegen `models/latest` (100.000 Test-Deals) | +6,36 ± 0,24 | +1,92 ± 0,21 | +4,44 ± 0,22 |
| `main_D:23200_ema` gegen `main_D:23200` (200.000 Entwicklungs-Deals) | +0,14 ± 0,07 | +0,02 ± 0,05 | +0,12 ± 0,06 |
| `main_D:23200_ema` gegen `coach_D:19200_ema` (200.000 Entwicklungs-Deals) | +3,06 ± 0,16 | +1,07 ± 0,13 | +2,00 ± 0,14 |

- +6,37 im Duell sind +1,37 ± 0,06 Seeger-Fabian-Punkte pro Spiel, nur Kartenspiel bei Farbspielen, ohne Reizen.
- Lernkurve gegen `coach_D:19200_ema` (je 60.000 Entwicklungs-Deals, `_ema`): 20200 +1,35 ± 0,27, 21200 +2,12 ± 0,28, 22200 +3,06 ± 0,28, 23200 rund +3,5 ± 0,3 (Zwischenstand des langen Duells). Ob die letzte Milliarde noch etwas brachte, ist damit nicht gesichert.
- `_ema` ist nicht schlechter, wird also wegen der ruhigeren Kartenwerte (D.4) bevorzugt.
- Kartenwerte (20.000 eigene Deals): Vorhersage minus Ergebnis +0,02 ± 0,52, bei `models/latest` +1,69 ± 0,52. Die Werte liegen im Mittel 3,7 Punkte unter `models/latest`, das Reizen muss vor der Übernahme geprüft werden (8.4).
- Schneider ist gegenüber `coach_D` kein Nachteil mehr (−0,01 ± 0,04).
- Das Ziel von Phase 3 (≥ +6) ist für D mit dem alten Netz schon erreicht. Maßstab für ein neues Netz ist jetzt `main_D:23200_ema`.

**Grafikspeicher (RTX 4070 Ti, Windows).** PyTorch belegt durch wechselnde Datengrößen immer mehr Speicher (16384 Spiele: 10,5 GB, gebraucht werden 2,4). Ist die Karte voll, lagert Windows in den RAM aus und das Tempo fällt von 300.000 auf 40.000 Züge/s oder weniger. `benchmark.py` misst zu kurz, um das zu zeigen.

| Versuch | Ergebnis |
|---|---|
| `--games 8192` | Läuft stabil mit rund 265.000 Zügen/s, auch mit Coach. Wird verwendet |
| `torch.cuda.empty_cache()` nach jedem Schritt | Rund 10 % langsamer, einzelne Einbrüche bei wenig freiem Speicher. Verworfen |
| `torch.cuda.set_per_process_memory_fraction(0.5)` | Kein nennenswerter Tempoverlust, auch mit 16384 Spielen und 3 GB Fremdbelegung stabil (307.000 Züge/s, nur 40 Schritte). Nicht eingebaut |

**Tempo bei Abwesenheit (Windows 11, 28.12.2026).** Der Hauptlauf fiel zweimal von rund 260.000 auf 175.000 Züge/s, solange niemand am PC war, und wurde danach wieder schnell. Wahrscheinliche Ursache: Windows drosselt Programme ohne sichtbares Fenster.

| Versuch | Ergebnis |
|---|---|
| Energieplan „Höchstleistung“ | Keine Wirkung, Tempo fiel trotzdem auf 175.000 Züge/s |
| Drosselung für den Prozess abschalten (`SetProcessInformation`, `ProcessPowerThrottling`) | Danach 85 Minuten durchgehend rund 265.000 Züge/s. In `train_fast.py` eingebaut |

### D.6 Prüfung der Annahmen für Phase 2 (28.12.2026)

Geprüft wurden drei Punkte aus 8.1: 6 Ergebnisklassen, Drücken in zwei Schritten und zusätzliche Eingaben. Alle Messungen liefen auf der CPU der Cloud-Session mit `models/latest`.

**Ausgaben und Eingaben.** Kleine Netze (altes Netz mit LSTM und 5×512) lernten von null aus 240.000 Farbspielen mit 10 % Zufallskarten, je Netz 1 Mio. Entscheidungen in einem Durchgang. Je Variante zwei Startwerte, Test auf 24.000 anderen Partien.
- *Verlust:* Punkte pro Entscheidung, die die gewählte Karte nach Urteil von `models/latest` kostet. Bei den Gegenspielern in Punkten des Alleinspielers.
- *Vorhersage:* mittlerer quadratischer Fehler gegen das echte Ergebnis.

| Variante | Verlust allein | Verlust gegen | Vorhersage allein | Vorhersage gegen |
|---|---|---|---|---|
| Eine Zahl (wie bisher) | 9,64 / 8,91 | 7,58 / 7,54 | 3535 / 3535 | 5008 / 5018 |
| Eine Zahl, doppelte Lernrate | 9,52 / 8,67 | 7,41 / 7,48 | 3503 / 3506 | 4983 / 4988 |
| **6 Klassen + Augen** | **8,45 / 8,41** | **6,98 / 6,95** | 3513 / 3500 | 5004 / 5010 |
| Siegchance, Punkte bei Sieg und Niederlage (AlphaDou, MSE) | 9,77 / 9,07 | 7,65 / 7,44 | 3537 / 3543 | 5043 / 5034 |
| Wie AlphaDou, Siegchance mit Kreuzentropie | 9,29 / 8,94 | 7,41 / 7,36 | 3521 / 3524 | 5032 / 5033 |
| Eine Zahl + Augen im Stich | 8,75 / 8,48 | 7,52 / 7,38 | 3523 / 3533 | 5005 / 5010 |
| Eine Zahl + wer den Stich hat | 9,22 / 8,74 | 7,06 / 7,06 | 3525 / 3539 | 4970 / 4972 |
| Eine Zahl + höchste Karte je Farbe | 9,33 / 8,98 | 7,59 / 7,57 | 3507 / 3506 | 5001 / 5003 |
| Eine Zahl + alle drei Eingaben | 8,58 / 8,26 | 6,90 / 6,92 | 3499 / 3501 | 4968 / 4962 |

Mit nur 250.000 Entscheidungen:

| Variante | Verlust allein | Verlust gegen | Vorhersage allein | Vorhersage gegen |
|---|---|---|---|---|
| Eine Zahl | 10,91 / 10,93 | 8,21 / 8,23 | 3816 / 3806 | 5339 / 5346 |
| 6 Klassen + Augen | 9,82 / 9,77 | 7,96 / 8,00 | 3886 / 3908 | 5493 / 5479 |
| Eine Zahl + alle drei Eingaben | 10,26 / 10,81 | 8,08 / 8,09 | 3775 / 3793 | 5320 / 5289 |

- Die 6 Klassen wählen bessere Karten, auch gegenüber der doppelten Lernrate. Das Ergebnis sagen sie nicht genauer vorher.
- 99,5 % der Streuung des Ergebnisses (Farbe) kommen von Sieg oder Niederlage. Deshalb bringt die Aufteilung nach AlphaDou hier kaum etwas.
- „Wer hat den Stich“ hilft den Gegenspielern bei beiden Startwerten. „Augen im Stich“ ist eine gewichtete Summe vorhandener Eingaben, der Gewinn beim Alleinspieler liegt im Bereich der Zufallsschwankung.
- **Grenzen:** Der Startwert allein ändert den Verlust des Alleinspielers um bis zu 0,9. Es sind nur 1 Mio. Entscheidungen, ohne Selbstspiel, und der Maßstab ist selbst ein Netz mit einer Zahl als Ausgabe. Der Test zeigt, was schneller lernt, nicht was am Ende stärker spielt.

**Drücken.** Werte aller 66 Paare aus `models/latest` für 21.806 Hände (Farbe) und 20.704 (Grand). Verlust = Punkte gegenüber dem besten Paar nach Urteil des Netzes.

| | Farbe | Grand |
|---|---|---|
| Hände mit mehreren lokalen Maxima (kein Tausch einer Karte verbessert das Paar) | 9,6 % | 5,8 % |
| Zwei Schritte, zweite Karte kennt die erste und ist gut gelernt | 0 | 0 |
| Zwei Schritte, zweite Karte beim Lernen der ersten noch zufällig | 0,42 | 0,34 |
| Beide Karten unabhängig bewertet | 1,47 | 2,40 |
| Netzfehler von 3 Punkten je Ausgabe: Paare / zwei Schritte | 0,72 / 0,74 | 0,78 / 0,80 |
| Netzfehler von 6 Punkten je Ausgabe: Paare / zwei Schritte | 2,20 / 2,40 | 2,38 / 2,71 |

Die 66 Paare machen heute rund 38 % aller Kartenbewertungen einer Partie aus (Farbe).

**Farbsortierung.** Anteil der Entscheidungen, bei denen der Gleichstand eine Rolle spielt (Karten in beiden Farben auf der Hand, Farben nicht identisch, je 3.000 Partien):

| | Farbe | Grand |
|---|---|---|
| Alleinspieler | 2,6 % | 10,7 % |
| Gegenspieler | 10,1 % | 16,4 % |

Das Netz sieht dieselbe Lage dann in zwei Schreibweisen und bewertet sie um 4–7 Punkte verschieden (5.3). Das Mitteln über die Schreibweisen brachte im Duell aber nichts Messbares (5.6), viel Spielstärke ist also nicht zu erwarten.

**Belege in den Papern**

| Annahme | Was die Paper zeigen |
|---|---|
| 6 Ergebnisklassen | AlphaDou hat 3 Ausgaben und änderte Netz, Reizen und Zugauswahl gleichzeitig, die Ausgabe wurde nie einzeln getestet. WagerWin lernt laut AlphaDou vor allem schneller und verliert bei OADMCDou gegen DouZero (−0,261 ± 0,043, mit weniger Rechenzeit trainiert). Stop Regressing testet viele geglättete Klassen, der Vorteil verschwindet großteils bei fester Spielweise (SARSA). Mixed Canonical League nutzt dieselben 6 Stufen, aber als Belohnung. Am ehesten stützt KataGo die Idee (Teilziele vorhersagen: Faktor 1,65) |
| Drücken in zwei Schritten | VRPO zerlegt Züge, damit es je Schritt höchstens 35 Aktionen gibt, ohne Vergleich mit ganzen Zügen. SDQN (https://arxiv.org/abs/1705.05035) findet mit Einzelschritten das globale Maximum, wo DDPG hängen bleibt. Zum Drücken selbst gibt es keinen Test |
| Zusätzliche Eingaben | Dagegen: PerfectDou gab DouZero abgeleitete Eingaben, ohne Verbesserung. Dafür: KataGo, Faktor 1,55, aber mit viel schwerer zu berechnenden Eingaben und kleinen Regeloptimierungen |

Von WagerWin, DouMH und RARSMSDou war nur das Abstract oder ein Zitat lesbar.

### D.7 Umsetzung von Phase 2 (29.12.2026)

**Was es jetzt gibt**

| Datei | Inhalt |
|---|---|
| `distill.py`, `skatzero/fast/distill.py` | Der Lehrer spielt und bewertet alle Karten, mehrere neue Netze lernen gleichzeitig aus denselben Partien |
| `skatzero/fast/network.py` | Netze V0 bis V4 mit allen Varianten aus 8.1, der Name beschreibt das Netz |
| `skatzero/fast/inputs.py` | Zusätzliche Eingaben, einzeln zuschaltbar |
| `skatzero/fast/play.py` | Alte und neue Netze spielen in derselben Engine, `duel.py` lädt beide |
| `compare_nets.py` | Duelle aller Netze eines Laufs gegen den Lehrer, mit Tabelle |
| `train_fast.py --grow` | Erweitert ein altes Netz um Residual-Blöcke, ohne dass Stärke verloren geht |
| [Anleitung zu Phase 2](ANLEITUNG_PHASE2.md) | Befehle für den PC |

**Abweichungen vom Plan**

- **Keine gespeicherten Partien:** Der Lehrer spielt laufend neue Partien, aus denen alle Kandidaten gleichzeitig lernen. Das spart den Datensatz, die Netze können nichts auswendig lernen, und jeder Kandidat sieht dieselben Daten.
- **Neues Lernziel „verlorene Punkte“:** Zusätzlich zu Kartenwerten und Rangfolge lernt das Netz direkt, möglichst wenige Punkte zu verschenken. Anlass: Im ersten Versuch verursachten 5 % der Entscheidungen rund 75 % des Verlusts, vor allem mit 3 bis 6 Karten auf der Hand.
- **V4 ergänzt:** Verlauf pro Stich, dieselbe kleine Schicht für alle 10 Stiche.
- **Eingabe `+sums` ergänzt:** Augen beider Seiten als 120 Eingaben „mindestens n Augen“. Keine neue Information, aber ähnliche Augenzahlen sind für das Netz dann auch ähnlich.
- **Erweitertes altes Netz ergänzt** (`--grow`): Zusätzliche Residual-Blöcke sehen den Spielzustand und wirken auf alle Schichten des alten Netzes. Am Anfang liefern sie 0, das Netz spielt also genau wie vorher. Alle alten Programme funktionieren damit weiter.
- **Reizhöhe ohne neues API-Argument:** Die nötige Spielstufe folgt aus `bid1`, `bid2` und der echten Trumpffarbe, die die API schon bekommt.
- **Verschoben auf Phase 4:** `api.py`, `test.py` und ONNX für die neuen Netze. Bis dahin funktionieren sie nur in `duel.py`.

**Messungen in der Cloud.** Alles im Kleinen auf der CPU: 1 bis 30 Mio. statt 200 bis 2.000 Mio. Entscheidungen, Lehrer ist `models/latest`. Die Läufe zeigen, ob alles funktioniert und was schneller lernt, nicht was am Ende stärker spielt.
- *Verlust:* Punkte pro Entscheidung, die das Netz nach Urteil des Lehrers verschenkt (allein / gegen / Drücken). Bei schwachen Netzen passt er gut zum Duell, bei starken unterschätzt er sie.
- *Duell:* Score gegen den Lehrer, je 8.000 Entwicklungs-Deals, ±0,9.
- *Lernzeit:* Sekunden für 1 Mio. Entscheidungen auf einem CPU-Kern.

Aufbau und Varianten (Farbspiel, je 2,5 Mio. Entscheidungen):

| Netz | Verlust | Duell | Lernzeit |
|---|---|---|---|
| `v4` | 1,39 / 1,37 / 0,37 | **−19,4** | 190 |
| `v1` | 1,44 / 1,41 / 0,38 | **−19,0** | 285 |
| `v2-1024x6` | 1,40 / 1,55 / 0,44 | −20,5 | 578 |
| `v2`, vier Läufe | 1,49–1,58 / 1,57–1,65 / 0,37–0,44 | −22,4 bis −23,6 | 178 |
| `v3` | 1,56 / 1,49 / 0,37 | −22,9 | 381 |
| `v2-value` | 1,56 / 1,61 / 0,47 | −23,4 | 166 |
| `v2-steps` | 1,52 / 1,62 / 0,45 | −24,4 | 176 |
| `v2+winner` | 1,54 / 1,50 / 0,43 | −21,6 | 180 |
| `v2+points` | 1,51 / 1,65 / 0,44 | −22,2 | 175 |
| `v2+sums` | 1,51 / 1,59 / 0,40 | −22,4 | 176 |
| `v2+highest` | 1,55 / 1,61 / 0,36 | −23,0 | 176 |
| `v2+level` | 1,55 / 1,61 / 0,39 | −23,1 | 180 |
| `v2+suits` | 1,51 / 1,59 / 0,46 | −23,4 | 171 |

- Der Verlauf pro Stich (`v4`) oder als LSTM (`v1`) ist gut 3 Punkte besser als der Verlauf pro Karte. `v4` lernt schneller und ist deshalb das Grundnetz für die Auswahl auf dem PC.
- Das größere Netz lag trotz der wenigen Daten eher vorn.
- CBAM, eine Zahl statt Klassen, Drücken in zwei Schritten und jede einzelne Eingabe liegen im Bereich der Zufallsschwankung. Auch fünf Eingaben zusammen brachten bei `v4` nichts (−22,8 gegen −22,2).

| Vergleich | Ergebnis |
|---|---|
| Altes gegen neues Netz, gleiche Partien und Lernziele (3,5 Mio.) | `v0` −39,9, `v2` −34,7. `v0` lernt auf der CPU 6-mal langsamer, weil es jede Karte einzeln durchrechnet |
| Lernziel „verlorene Punkte“ (`v2`, 1,5 Mio.) | ohne −36,8, mit −30,8 |
| Gewicht von Rangfolge und verlorenen Punkten 3 oder 10 (`v4`, 1,5 Mio.) | −26,0 und −22,2, deshalb 10. Mit 30 kaum besser, aber die Kartenwerte werden ungenau |
| Ohne Zufallskarten, mit der Hälfte Schüler-Partien (`v2`, 1,5 Mio.) | −30,4 und −29,5 statt −30,8, also kein Unterschied |
| Grand (1,5 Mio.) | `v4` −23,0 ± 1,2, `v0` −39,0 ± 1,3, `v4` mit fünf Eingaben −23,2 ± 1,2 |
| Erweitertes altes Netz: Ein älterer Stand lernt 1,2 Mio. Entscheidungen von `models/latest` | unverändert −2,95 ± 0,57, mit Blöcken 512x4 −1,73 ± 0,56, direkt gegeneinander +0,27 ± 0,49. Es verliert also nichts, ein Vorteil ist im Kleinen nicht belegt |

Langer Lauf (`v4`, Farbspiel, 30 Mio. Entscheidungen, ab der Hälfte mit Schüler-Partien, 50 Minuten auf 4 Kernen):

| Mio. Entscheidungen | Verlust | Duell gegen den Lehrer | als Alleinspieler | als Gegenspieler |
|---|---|---|---|---|
| 5 | 1,15 / 1,15 / 0,29 | −12,5 ± 0,9 | −7,2 | −5,3 |
| 10 | 0,92 / 0,90 / 0,22 | −6,0 ± 0,8 | −4,2 | −1,7 |
| 15 | 0,85 / 0,82 / 0,19 | −2,9 ± 0,8 | −2,8 | −0,2 |
| 20 | 0,82 / 0,78 / 0,18 | −2,4 ± 0,8 | −1,9 | −0,5 |
| 25 | 0,77 / 0,74 / 0,17 | −1,4 ± 0,8 | −1,8 | +0,5 |
| 30 | 0,76 / 0,75 / 0,17 | **−1,5 ± 0,6** | −2,1 | +0,6 |

- Der letzte Stand noch einmal mit `duel.py` auf 20.000 anderen Deals: −1,42 ± 0,50 (allein −2,13 ± 0,43, gegen +0,71 ± 0,46).
- Das Ziel aus 8.1 (höchstens 0,5 schwächer) ist damit auf dem PC realistisch, dort lernt das Netz mit rund 70-mal so vielen Entscheidungen. `main_D` ist als Lehrer allerdings stärker als `models/latest`.
- Der Verlust sinkt zuletzt kaum noch, obwohl das Netz im Duell weiter aufholt: Es spielt manchmal anders als der Lehrer, aber nicht schlechter. Entscheidend ist immer das Duell.

Selbstspiel von null (Farbspiel, je 2 Mio. Entscheidungen, nur Lernen aus Ergebnissen wie in Phase 3). Duelle gegen den ersten Lauf von `v0`, 8.000 Deals, ±1,2:

| Netz | Score | als Alleinspieler | als Gegenspieler |
|---|---|---|---|
| `v0`, zweiter Lauf | −6,9 | −6,1 | −0,8 |
| `v4`, zwei Läufe | +5,5 / +8,5 | +7,2 / +11,5 | −1,8 / −3,0 |
| `v4-value` | +13,6 | +12,5 | +1,1 |
| `v1` | +4,2 | +6,4 | −2,3 |
| `v4` mit gemeinsamem Grundwert aller Karten (Dueling), zwei Läufe | +4,3 / +18,8 | +8,8 / +18,1 | −4,5 / +0,6 |
| `v4` mit Lernrate 3e-4 statt 1e-3 | +1,5 | +2,6 | −1,1 |
| `v4` mit eigenem Netz je Gegenspieler | −17,1 | −7,1 | −10,0 |

- Alle neuen Netze mit einem gemeinsamen Gegenspieler-Netz lernen auch im Selbstspiel schneller als das alte. Der Vorsprung kommt ganz aus dem Alleinspiel, als Gegenspieler gibt es keinen klaren Unterschied.
- Getrennte Netze für die beiden Gegenspieler waren klar schlechter, das gemeinsame Netz aus 8.1 bleibt. Eine Ausgabe mit der Karte als Eingabe wie im alten Netz war nach 0,4 Mio. Entscheidungen nicht besser und wurde abgebrochen.
- Zwei gleiche Läufe unterscheiden sich um bis zu 15 Punkte. **Für Phase 3 heißt das:** Varianten nie nach einem einzelnen Selbstspiel-Lauf von null auswählen und besonders auf das Gegenspiel achten.

**Prüfung:** Ein zweiter Agent hat 34.788 Trainingsbeispiele mit einer eigenen Umsetzung nachgerechnet (keine Abweichung) und kein Leck verdeckter Karten gefunden. Seine Funde bei abgebrochenen und fortgesetzten Läufen sind behoben und durch Tests abgedeckt. Eingaben, legale Karten und Ergebnisse der alten Netze sind in 190.756 Lagen bitgleich geblieben. Der GPU-Code lief auf einem simulierten CUDA-Gerät, die Netze auch mit PyTorch 2.1.2 und dem Windows-Python unter Wine.

**Nicht geprüft:** echte GPU, echtes Windows, Läufe über Stunden. **Eine höhere Spielstärke ist noch nicht gemessen**, die Übertragung soll den Lehrer erst einmal nur erreichen.

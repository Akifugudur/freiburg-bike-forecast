# Radverkehrsprognose Freiburg

[English](README.md) · **Deutsch**

Stündliche Prognosen des Radverkehrs an den automatischen Zählstellen in Freiburg im Breisgau, für die nächsten 48 Stunden.

Das Projekt lädt die offenen Zähldaten der Stadt und Wetterdaten herunter, trainiert ein Gradient-Boosting-Modell auf mehr als zehn Jahren stündlicher Zählwerte und stellt die Prognosen über eine API und eine Karte bereit. Jede Prognose wird gespeichert. Sobald die echten Zählwerte veröffentlicht sind, wird das Modell also auch daran gemessen, was es tatsächlich vorhergesagt hat.

**Live-Karte:** [akifugudur.github.io/freiburg-bike-forecast](https://akifugudur.github.io/freiburg-bike-forecast/), jeden Morgen aktualisiert.

![Karte und Prognose für die Wiwilibrücke](docs/screenshot.png)

## Ergebnisse

Getestet wurde das Modell auf den letzten vier Monaten der Daten, die es beim Training nicht gesehen hat. Die Zahlen unten stammen aus dem Lauf vom 2. Dezember 2026: 31. Juli – 27. November 2026, 38.953 Stationsstunden. (Für den 3. bis 16. November hat MobiData BW noch keine Daten veröffentlicht, diese Tage fehlen.) Der Testzeitraum rückt mit jedem täglichen Lauf weiter, die [Live-Karte](https://akifugudur.github.io/freiburg-bike-forecast/) zeigt daher immer die aktuellen Zahlen.

Verglichen wird das Modell mit zwei einfachen Prognosen, die bei Verkehrsdaten schwer zu schlagen sind.

| Methode | WAPE stündlich | WAPE täglich |
|---|---:|---:|
| Gleiche Stunde letzte Woche | 20,1 % | 14,6 % |
| Mittel derselben Stunde über die letzten 4 Wochen | 24,7 % | 20,6 % |
| **LightGBM** | **12,8 %** | **7,7 %** |

WAPE ist die Summe der absoluten Fehler geteilt durch die Summe der gezählten Räder. Anders als der einfache prozentuale Fehler wird sie nachts, wenn kaum Räder gezählt werden, nicht beliebig groß.

- Das Modell ist an jeder Zählstelle besser als „gleiche Stunde letzte Woche“. An der Wiwilibrücke zum Beispiel, der meistbefahrenen Stelle mit im Mittel rund 420 Rädern pro Stunde, liegt der stündliche Fehler bei 9,3 % statt 16,8 %.
- Regenstunden sind schwieriger: 26,0 % Fehler, gegenüber 12,3 % bei trockenem Wetter.
- Am ungenauesten sind die ruhigeren Stellen am Stadtrand (17–33 %). Dort werden wenige Räder gezählt, sodass Zufallsschwankungen stärker ins Gewicht fallen, und die meisten zählen erst seit Dezember 2025.

### Mit Wettervorhersage statt gemessenem Wetter

Die Tabelle oben gibt dem Modell das tatsächlich gemessene Wetter. Im Betrieb hat es aber nur eine Wetter*vorhersage*, und die liegt manchmal daneben. Um das zu messen, wird jede Teststunde noch einmal vorhergesagt, mit dem Wetter, wie es einen und zwei Tage vorher prognostiziert wurde. Diese Daten stammen aus der [Previous Runs API von Open-Meteo](https://open-meteo.com/en/docs/previous-runs-api). Das Modell selbst bleibt unverändert.

| Wetter für das Modell | WAPE stündlich | WAPE täglich | Regenstunden | Im 80-%-Bereich |
|---|---:|---:|---:|---:|
| Gemessen | 12,8 % | 7,7 % | 26,0 % | 78,4 % |
| Vorhersage 1 Tag vorher | 13,8 % | 8,8 % | 42,1 % | 77,3 % |
| Vorhersage 2 Tage vorher | 13,4 % | 8,3 % | 37,1 % | 78,5 % |

- **Der realistische Fehler liegt etwa einen Punkt höher**: 13,4–13,8 % statt 12,8 %. Das ist immer noch weit unter den 20,1 % von „gleiche Stunde letzte Woche“.
- **Am stärksten leidet der Regen.** In Regenstunden steigt der Fehler von 26 % auf 37–42 %, weil eine Vorhersage oft verfehlt, wann und wo ein Schauer fällt. In trockenen Stunden steigt er nur von 12,3 % auf 12,5–12,8 %. Regenstunden sind selten, deshalb tragen beide etwa gleich viel zum Gesamtverlust bei.
- Die Vorhersage von einem Tag vorher ist hier nicht besser als die von zwei Tagen vorher. In diesem Zeitraum sagte sie nur in 5,5 % der Stunden Regen (0,5 mm oder mehr) voraus, gemessen wurden 7,5 %. Sie hat also mehr Schauer verpasst. Die Vorhersage von zwei Tagen vorher kam auf 7,6 %.

`bikecast update` lädt diese vergangenen Vorhersagen herunter, und `bikecast train` wiederholt den Vergleich bei jedem Lauf.

### Was jede Gruppe von Merkmalen beiträgt

Um den Beitrag jeder Gruppe zu messen, wird das Modell ohne diese Gruppe neu trainiert und auf denselben vier Monaten getestet:

| Modell | WAPE stündlich | In den Schulferien | Bis 2 Wochen um Vorlesungsbeginn oder -ende |
|---|---:|---:|---:|
| Alle Merkmale | **12,8 %** | **13,0 %** | **12,8 %** |
| ohne Schulferien | 13,0 % | 13,2 % | 13,3 % |
| ohne Vorlesungszeiten der Universität | 12,9 % | 13,2 % | 12,9 % |
| ohne Feiertage und Weihnachtszeit | 13,1 % | 13,3 % | 13,5 % |
| ohne Wetter | 17,0 % | 16,0 % | 18,5 % |

- **Das Wetter ist am wichtigsten.** Ohne Wetter steigt der Fehler um ein Drittel.
- **Die Kalendergruppen helfen jeweils ein wenig**, um 0,1–0,3 Punkte. Diese Unterschiede sind so klein, dass sie sich von einem Testzeitraum zum nächsten ändern können: In einem früheren Zeitraum (Juli bis Anfang November) senkten die Schulferien den Fehler während der Ferien von 13,4 % auf 12,7 %, in diesem von 13,2 % auf 13,0 %.
- **Die Vorlesungszeiten der Universität** kamen zuletzt dazu. An der Wiwilibrücke liegt der Verkehr an Werktagen in den zwei Wochen nach Vorlesungsbeginn im Median 15 % höher als in den zwei Wochen davor (2013–2026, ohne Schulferien und Feiertage; ein Teil davon ist die Jahreszeit, denn das Sommersemester beginnt, wenn es wärmer wird). Das Modell gewinnt weniger, als das vermuten lässt: 12,9 % auf 12,8 %, und rund um den Semesterwechsel fast nichts. Vermutlich erfassen der Wert der Vorwoche und das 4-Wochen-Mittel das neue Niveau innerhalb einer Woche, und der Tag im Jahr trägt den üblichen Zeitpunkt, sodass die genauen Daten wenig hinzufügen. Der Testzeitraum enthält nur einen Vorlesungsbeginn (19. Oktober), im Frühjahr kann das anders aussehen.

`bikecast train` führt diesen Vergleich jedes Mal aus und speichert ihn in `models/metrics.json`.

### Prognosebereich

Eine einzelne Zahl verschweigt, wie sicher sich das Modell ist. Deshalb kommt jede Prognose mit einem 80-%-Bereich. Zwei zusätzliche LightGBM-Modelle sagen das 10-%- und das 90-%-Quantil vorher. Die Karte zeigt den Bereich als Band um die Prognose.

Die reinen Quantilmodelle sind zu selbstsicher: Im Testzeitraum lagen nur 73,4 % der echten Werte im Bereich und 19,3 % darunter. Der Bereich wird deshalb mit Conformal Prediction kalibriert. Auf Stunden, auf denen die Modelle nicht trainiert wurden, misst der Code, wie weit die echten Werte außerhalb jeder Grenze lagen, relativ zur Prognose, und verbreitert jede Seite, bis 10 % dieser Stunden außerhalb liegen.

Die erste Version kalibrierte einmal, auf den 30 Tagen vor dem Testzeitraum. Wie gut das funktionierte, hing von der Jahreszeit ab: 84,1 % Abdeckung in einem Lauf, 75,6 % im nächsten, als die 30 Tage in den Juli fielen und die Korrektur nicht zum Herbst passte. Inzwischen wird der Bereich **jeden Tag auf den letzten 30 Tagen neu kalibriert**:

- Im Backtest nutzt der Bereich für jeden Testtag nur die Stunden, die zum Zeitpunkt der Prognose schon veröffentlicht waren, also mindestens vier Tage früher.
- Die Fehler werden mit der Wettervorhersage gemessen, nicht mit dem gemessenen Wetter, weil auch die ausgelieferten Prognosen nur die Vorhersage haben.
- Der tägliche Lauf macht es genauso: Der Bereich für morgen wird auf den letzten 30 Tagen des Testzeitraums kalibriert.

| Kalibrierung | Im Bereich | Darunter | Darüber | Mittlere Breite |
|---|---:|---:|---:|---:|
| keine (Quantilmodelle) | 71,2 % | 21,7 % | 7,1 % | 40 % des Verkehrs |
| einmal, auf 30 Tagen vor dem Test | 74,5 % | 18,7 % | 6,8 % | 43 % des Verkehrs |
| **laufend, letzte 30 Tage** | **77,3 %** | **13,3 %** | **9,4 %** | **45 % des Verkehrs** |
| Ziel | 80 % | 10 % | 10 % | |

Alle Zeilen verwenden die Wettervorhersage von einem Tag vorher. Die laufende Kalibrierung bringt die obere Seite auf das Ziel und verkleinert die Lücke an der unteren Seite von 9 auf etwa 3 Punkte, bei einem nur 3 Punkte breiteren Bereich. Bei Regen reicht sie noch nicht (51,8 % Abdeckung), weil der Verkehr dann stärker zurückgeht, als die Wettervorhersage erwarten lässt. Das Prognoseprotokoll prüft den Bereich auch an echten Prognosen.

### Warum diese Prognose?

Die Karte erklärt jede Prognose. Für die nächsten 24 Stunden der gewählten Zählstelle zeigt sie, wie stark Temperatur, Niederschlag und Wind die Prognose verändern, und Feiertage oder Ferien, wenn welche in diesen Zeitraum fallen. Fährt man mit der Maus über die Prognoselinie, sieht man dasselbe für einzelne Stunden. An einem kalten Novembertag heißt es zum Beispiel: bei durchschnittlichem Wetter rund 3.700 Räder, vorhergesagt 3.200, Temperatur −14 %.

Die Werte sind SHAP-Werte, die LightGBM für Baummodelle exakt berechnet (`pred_contrib`). Mit dem Poisson-Ziel sagt das Modell die Exponentialfunktion der Summe aller Beiträge vorher. Jede Gruppe von Merkmalen multipliziert die Prognose also mit einem Faktor, und diese Faktoren lassen sich als Prozente lesen. Alles, was nicht angezeigt wird (Zählstelle, Tages- und Wochenzeit, Jahreszeit, jüngste Zählwerte), bildet das übliche Niveau. Ein Test prüft, dass die Beiträge zusammen die Prognose ergeben.

## Was den Radverkehr in Freiburg bestimmt

Dreizehn Jahre stündlicher Zählwerte erzählen auch eine Geschichte. Die Diagramme erzeugt [`analysis/insights.py`](analysis/insights.py) aus denselben Daten; ihre Beschriftungen sind englisch.

**Langfristiges Wachstum.** An der Wiwilibrücke, der ältesten Zählstelle, stieg der Verkehr von 6.700 Rädern am Tag im Jahr 2013 auf 9.900 im Jahr 2025, ein Plus von 48 %. Die Pandemie warf ihn 2020 um 13 % zurück, seit 2022 liegt er wieder auf dem Niveau von 2019. Das ist eine Brücke, nicht die ganze Stadt, aber die einzige Zählstelle mit ausreichend langer Geschichte.

![Mittlere Räder pro Tag an der Wiwilibrücke, 2013–2026](docs/figures/trend.png)

**Der Lockdown 2020.** An Werktagen im April 2020 fuhren 38 % weniger Menschen über die Brücke als im April 2019. Die Morgenspitze verlor 48 %, die Abendspitze nur 30 %. Der Rückgang lag also vor allem im Pendelverkehr. Im April 2025 lag der Verkehr 12 % über dem Niveau vor der Pandemie.

![Mittlerer Werktag im April 2019, 2020 und 2025](docs/figures/lockdown.png)

**Regen.** Jede Stunde am Tag wird mit trockenen Stunden derselben Zählstelle, desselben Monats, Wochentags und derselben Uhrzeit verglichen, damit Jahreszeit und Berufsverkehr das Ergebnis nicht verfälschen:

- Nieselregen: 9 % weniger Radfahrende
- leichter Regen: 20 % weniger
- starker Regen: 28 % weniger

Selbst bei starkem Regen fahren noch etwa drei Viertel der üblichen Radfahrenden. In Regenstunden ist auch das Modell am ungenauesten (26,0 % Fehler, gegenüber 12,3 % bei trockenem Wetter).

![Veränderung der Radfahrenden nach Regenstärke](docs/figures/rain.png)

**Werktage und Wochenenden.** Werktage haben zwei scharfe Pendelspitzen, um 8 und um 17 Uhr. Am Wochenende gibt es eine breite Spitze am frühen Nachmittag und insgesamt 44 % weniger Radfahrende. Ein Sonntag verändert den Verkehr also stärker als starker Regen.

![Mittlere Stunde an Werktagen und Wochenenden, 2025](docs/figures/week.png)

## So funktioniert es

```
MobiData BW (Eco-Counter)  ─┐
stündliche Zählwerte, 2013 →│    bikecast update     bikecast train        bikecast forecast
                            ├──▶ counts.parquet ───▶ LightGBM-Modell ───▶ forecasts/*.parquet
Open-Meteo                  │    weather.parquet     metrics.json                │
Archiv + Vorhersage        ─┘                                                    ▼
                                                                  FastAPI  ──▶ Karte (Leaflet, Chart.js)
```

**Daten.** Die Eco-Counter-Zählstellen der Stadt veröffentlicht MobiData BW, das Mobilitätsdatenportal des Landes Baden-Württemberg, als eine Datei pro Monat und eine rollierende Sieben-Tage-Datei, die täglich aktualisiert wird. `bikecast update` speichert die Monatsdateien zwischen und behält die Freiburger Zeilen jeder Tagesdatei als Momentaufnahme. Das ist wichtig, weil die Datei des laufenden Monats nur ab und zu aktualisiert wird; ohne die Momentaufnahmen würden einige Wochen fehlen. Beim Einlesen wird bereinigt:

- Zeitstempel werden in UTC umgerechnet. Einige Zeilen der Quelle haben keine Zeitzonenangabe; sie werden als deutsche Ortszeit gelesen.
- Eine Zählstelle, deren Hardware ersetzt wurde, behält eine durchgehende Zeitreihe.
- Tage, an denen eine Zählstelle null Räder oder weniger als 20 Stunden gemeldet hat, werden als Ausfälle verworfen, statt als ruhige Tage gelernt zu werden.

**Merkmale.** Alles, was das Modell verwendet, muss zum Zeitpunkt der Prognose bekannt sein:

- Kalender: Uhrzeit (Ortszeit), Wochentag, Tag im Jahr, Feiertage und Schulferien in Baden-Württemberg, die Weihnachtszeit und die Vorlesungszeiten der Universität Freiburg
- Wetter für die Zielstunde: Temperatur, Niederschlag, Niederschlag der letzten drei Stunden, Wind
- frühere Zählwerte derselben Stelle: 4 Tage, 1 Woche und 2 Wochen vorher sowie das Mittel derselben Stunde über die letzten 4 Wochen

Veröffentlichte Zählwerte hinken bis zu zwei Tage hinterher, und die Prognose reicht zwei Tage voraus. Der kürzeste Abstand beträgt deshalb vier Tage, und ein Test prüft, dass die Zählwerte der letzten vier Tage kein Merkmal verändern können.

**Modell.** Ein einziges LightGBM-Modell deckt alle Zählstellen ab, mit der Zählstelle als kategorialem Merkmal; neue Stellen übernehmen so Muster der alten. Es verwendet ein Poisson-Ziel, weil die Zielwerte Zählungen sind. Die Aufteilung erfolgt zeitlich: Training, dann 30 Tage für Early Stopping, dann die vier Testmonate. Nach der Auswertung wird das Modell für den Betrieb auf allen Daten neu trainiert.

Die wichtigsten Merkmale sind das 4-Wochen-Mittel und der Wert der Vorwoche; das Modell lernt vor allem, sie für Wetter, Feiertage und Jahreszeit zu korrigieren.

## Ausführen

Benötigt Python 3.11 oder neuer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

bikecast update     # Zählwerte (rund 170 Dateien) und Wetter herunterladen
bikecast train      # trainieren, auswerten, models/ schreiben (einige Minuten)
bikecast forecast   # die nächsten 48 Stunden vorhersagen und frühere Prognosen bewerten
bikecast serve      # http://127.0.0.1:8000
bikecast export     # oder: Karte und Daten als statische Website nach site/ schreiben
```

Die Karte ist standardmäßig auf Deutsch, mit einem Umschalter auf Englisch.

### Tägliche Aktualisierung

Der Workflow [`Daily forecast`](.github/workflows/daily.yml) läuft jeden Morgen um 05:30 UTC, nachdem MobiData BW seine Daten aktualisiert hat. Ein Lauf dauert auf den Runnern von GitHub etwa vier Minuten, einschließlich der Vergleichsläufe, deshalb werden die Modelle jeden Tag neu trainiert statt gespeichert. Jeder Lauf:

1. lädt die neuen Zählwerte und das Wetter herunter,
2. trainiert das Modell neu und sagt die nächsten 48 Stunden vorher,
3. veröffentlicht die Karte als statische Website auf GitHub Pages,
4. schreibt die täglichen Momentaufnahmen, das Prognoseprotokoll und die vergangenen Wettervorhersagen in den Branch `data`. Das sind rund 20 kB pro Tag. Der Branch wird bei jedem Lauf überschrieben, sodass das Repository nicht mit jeder Aktualisierung wächst.

Fehlgeschlagene Downloads werden mehrmals wiederholt, damit ein kurzer Netzwerkfehler nicht die Prognose eines ganzen Tages kostet.

Einrichtung für einen Fork: unter *Settings → Pages* als Quelle *GitHub Actions* wählen und den Workflow unter *Actions* einmal von Hand starten. GitHub pausiert zeitgesteuerte Workflows in Repositories, die 60 Tage lang keine Aktivität hatten.

### API

| Methode | Pfad | |
|---|---|---|
| GET | `/api/sites` | Zählstellen mit Standort und Prognosesumme für die nächsten 24 h |
| GET | `/api/sites/{id}?days=7` | Gemessene Werte der letzten Tage, die stündliche Prognose mit Bereich und Einflüssen und die Erklärung für die nächsten 24 h |
| GET | `/api/metrics` | Testergebnisse und Genauigkeit der protokollierten Prognosen |
| GET | `/docs` | Interaktive API-Dokumentation |

## Tests

```bash
pytest
ruff check src tests
```

Die Tests laufen auf synthetischen Daten und brauchen kein Netzwerk. Sie decken ab:

- Einlesen und Zeitzonen
- Wiederholung fehlgeschlagener Downloads
- das Entfernen von Ausfällen
- dass die Verzögerungsmerkmale nie weniger als vier Tage zurückblicken
- die zeitliche Aufteilung
- den Backtest mit Wettervorhersage und die laufende Kalibrierung
- die Tabelle der Vorlesungszeiten und ihre Grenzen in Ortszeit
- dass die Erklärungen zusammen die Prognose ergeben
- den Prognosehorizont
- die Bewertung protokollierter Prognosen
- die API

GitHub Actions führt sie bei jedem Push aus.

## Projektstruktur

```
src/bikecast/
├── ingest.py      Zählwerte herunterladen und bereinigen
├── http.py        Downloads mit Wiederholung
├── weather.py     Open-Meteo: Archiv, Vorhersage und vergangene Vorhersagen
├── school.py      Schulferien in Baden-Württemberg
├── features.py    Kalender-, Wetter- und Verzögerungsmerkmale
├── train.py       Vergleichsverfahren, LightGBM, Auswertung
├── predict.py     Prognosen, Prognoseprotokoll und laufende Bewertung
├── api.py         FastAPI-Anwendung
├── export.py      statische Website für GitHub Pages
├── cli.py         Befehl `bikecast`
├── data/          Vorlesungszeiten der Universität
└── static/        Kartenseite
analysis/
└── insights.py    Diagramme und Zahlen für „Was den Radverkehr in Freiburg bestimmt“
tests/
```

## Grenzen und nächste Schritte

- **Vorlesungszeiten nach dem Sommersemester 2028** sind noch nicht bekannt. Die Tabelle in `src/bikecast/data/lecture_periods.csv` muss von Hand ergänzt werden, sobald die Universität neue Termine veröffentlicht.
- **Ein Wetterpunkt** gilt für die ganze Stadt. Für die Innenstadt passt das, für die Zählstellen in den umliegenden Orten weniger.
- **Bereich bei Regen.** Die laufende Kalibrierung behandelt alle Stunden gleich, deshalb ist der Bereich bei Regen viel zu schmal (51,8 % Abdeckung) und bei trockenem Wetter nahe am Ziel (78,6 %). Regen- und Trockenstunden getrennt zu kalibrieren, würde einen Teil davon beheben.
- **Regenvorhersagen.** Mit Wettervorhersage sind Regenstunden die größte Fehlerquelle. Die vorhergesagte Regenwahrscheinlichkeit zu nutzen, nicht nur die Menge, könnte helfen.

## Daten und Lizenzen

- Radzählungen: Stadt Freiburg im Breisgau, Eco-Counter-Zählstellen, über [MobiData BW](https://mobidata-bw.de/), [Datenlizenz Deutschland – Namensnennung 2.0](https://www.govdata.de/dl-de/by-2-0).
- Wetter: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0), einschließlich der Previous Runs API für vergangene Vorhersagen.
- Schulferien: [OpenHolidays API](https://www.openholidaysapi.org/).
- Vorlesungszeiten: [Universität Freiburg, Semester- und Vorlesungszeiten](https://uni-freiburg.de/studium/im-studium/semester-und-vorlesungszeiten/), für frühere Jahre die archivierten Fassungen im [Internet Archive](https://web.archive.org/).
- Kartenkacheln: © OpenStreetMap-Mitwirkende.

## Autor

Mehmet Akif Üğüdür

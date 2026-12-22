# Discount Decision Engine

[English](README.md)

Die Engine entscheidet, wer einen Gutschein bekommt, wie hoch er ist und wer keinen bekommt, damit ein festes Budget möglichst viel zusätzlichen Gewinn bringt.

**Bei halben Gutscheinkosten bringen wahrscheinliche Käufer 43 % der zusätzlichen Verkäufe. Diese Engine bringt 67 %, und 71 %, wenn sie direkt auf Gewinn trainiert wird.** Einmalig gemessen an 2,8 Millionen Kunden eines randomisierten Werbeexperiments, die bei keiner Entscheidung eine Rolle gespielt hatten.

![Zusätzliche Verkäufe für jedes Budget](docs/images/final_test.png)

Der Unterschied zwischen den beiden Varianten der Engine ist **nicht** eindeutig: +3,4 Prozentpunkte, mit einem 95-%-Intervall von −2,3 bis +9,0. Deshalb bleibt die zweistufige Variante der Standard.

## Drei Datenebenen, die nie vermischt werden

| Ebene | Was sie zeigt |
|---|---|
| Criteo: 14 Millionen echte, randomisierte Werbekontakte | Welches Modell Kunden am besten ordnet. Keine Eurobeträge |
| Hillstrom: 64.000 echte, randomisierte E-Mails | Ob sich eine persönliche Auswahl zwischen E-Mails lohnt |
| Ein simulierter Shop | Eurobeträge, Gutscheinwerte und das Dashboard |

## Was nicht funktioniert hat

- **Persönliche Auswahl zwischen zwei E-Mails.** Eine E-Mail für alle war genauso gut.
- **Übliche Kennzahlen.** Qini und AUUC bevorzugen wahrscheinliche Käufer, also die schlechteste Wahl, sobald Gutscheine Geld kosten.
- **Training auf Gewinn als sicherer Vorteil.** Im Schnitt liegt es vorn, aber nicht eindeutig. Wenn Gutscheine nicht wirken, ist es schlechter.
- **Ein kleiner, verrauschter Test.** Die Engine verschickt dann nichts und verpasst einen echten Gewinn.

Mehr dazu: [Entscheidungsvorlage](reports/decision_memo_de.md). Installation und alle Berichte stehen in der [englischen Fassung](README.md).

## Urheberschaft

Dhakshitha Mohan Rao. Code: [MIT](LICENSE). Die Datensätze sind nicht enthalten und behalten ihre eigenen Bedingungen.

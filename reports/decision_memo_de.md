# Entscheidungsvorlage: Wer soll einen Gutschein bekommen?

**Empfehlung.** Schicken Sie Gutscheine nicht länger an die Kunden, die am wahrscheinlichsten kaufen. Testen Sie den Plan der Engine live mit einer zufälligen Kontrollgruppe, und führen Sie ihn nur ein, wenn der Test einen Gewinn zeigt.

**Alle Eurobeträge in dieser Vorlage stammen aus einem simulierten Shop. Sie zeigen, wie die Engine entscheidet, und nicht, was Ihr Shop verdienen wird.**

## Warum

- Wahrscheinliche Käufer kaufen oft auch ohne Gutschein. In einem echten, randomisierten Werbeexperiment mit 2,8 Millionen Kunden brachten sie bei halben Gutscheinkosten nur **43 %** der zusätzlichen Verkäufe. Das ist nicht besser als eine zufällige Auswahl. Die Engine kam auf **67 %** (95-%-Intervall: 61 bis 74).
- Die Engine zeigt auch, wann Schluss ist. Im simulierten Shop brachte mehr Budget ab etwa 38.000 € keinen zusätzlichen Gewinn.

## So sieht der Plan aus

Simulierter Shop mit 100.000 Kunden und einem Budget von 20.000 €:

| Plan | Gutscheine | Erwarteter Gewinn | 95-%-Intervall |
|---|---|---|---|
| **Engine** | 22.600 | **15.654 €** | 10.638 € bis 20.670 € |
| Zufällige Kunden | 26.187 | 1.621 € | −2.869 € bis 6.112 € |
| Wahrscheinliche Käufer | 16.673 | −4.295 € | −9.097 € bis 507 € |

10.000 Kunden bekommen absichtlich nichts. Sie sind die Kontrollgruppe, die später zeigt, was die Gutscheine wirklich bewirkt haben.

## Risiken

- **Der Effekt kann zu klein sein.** Dann empfiehlt die Engine, nichts zu verschicken. In zwei von vier simulierten Welten war das richtig. In einer dritten, mit einem kleinen und verrauschten Test, entging ihr ein Gewinn.
- **Kunden können lernen, auf Gutscheine zu warten.** Das wird hier nicht gemessen. Behalten Sie nach der Einführung eine Kontrollgruppe bei.
- **Gutscheine erreichen nicht alle Altersgruppen gleich.** Im simulierten Shop bekamen 30 % der Kunden unter 30 einen Gutschein, aber nur 17 % der Kunden ab 60. Prüfen Sie das mit Ihren eigenen Kunden.

## Offene Rechtsfragen

- Nach Art. 246a § 1 EGBGB müssen Shops angeben, wenn ein Preis durch eine automatisierte Entscheidung personalisiert wurde. **Ob ein persönlicher Gutschein darunter fällt, muss vor dem Test anwaltlich geklärt werden.**
- Profiling braucht eine Rechtsgrundlage nach der DSGVO, und Kunden müssen der Werbung wirksam widersprechen können.

## Worüber zu entscheiden ist

Genehmigen Sie einen [Live-Test](test_design.md) mit drei Gruppen: kein Gutschein, heutige Regel und Engine. Bei einer Kaufrate von rund 8 % braucht man etwa 19.200 Kunden je Gruppe, um eine Änderung von 10 % zu erkennen. Bei einer Rate von 0,31 % sind es etwa 530.000.

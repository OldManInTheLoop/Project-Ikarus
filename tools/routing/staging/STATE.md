Auftrag: MAGNITUDE-012. RAM-Ring für B70-Experten-Staging zum Standard machen, Board vorab lesen und Grund mitteilen.
Erledigt: #697/698 gelesen. Aktiver Staging-Einstieg auf main ist cache-build.sh, daneben #698 auf codex/magnitude-011. Fremde Änderungen in main bleiben unberührt.
Naechster Schritt: Prozesslokale Vorgabe vor zeInit mit Rückweg zur Treibervorgabe, CPU-Test und Build beider Varianten.
Erledigt: Beide generierten Cache-Builds kompiliert. Neun CPU-Fälle und execve-Kontrolle vor Ausgabedatei und Modellstart in FP16 und FP32. #699 angekündigt.
Naechster Schritt: Standard auf main und im #698-Laufprogramm einbinden, Treiberzuordnung nach Übergabe prüfen.
Erledigt: main 5a1cca2 und codex/magnitude-011 c74e8fc mit identischer Startregel. #700 informiert, Entscheidungsentwurf codex-magnitude-012-20261220. Diagnose 93f1452 startet ohne vorgegebenen NEO-Schalter.
Naechster Schritt: Nach Freimeldung Board und Last prüfen, Allokationslog und Bitvergleich gegen driver.
Erledigt: #705–706 B70 frei. Kurztest 36 RAM-Ringzuordnungen, Kontrolllauf 39 lokale. Alle 24 vollständigen Ausgaben und das Routing bitgleich. Dokumentation und Rohbelege 43da4c1. Brain codex-magnitude-012-smoke-20261220.
Naechster Schritt: Auftrag abgeschlossen. Neue Staging-Builds verwenden die Vorgabe. Keine Änderung an laufenden Programmen.

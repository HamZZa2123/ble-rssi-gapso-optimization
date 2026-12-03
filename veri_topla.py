import serial
import csv
import time
import os

# --- AYARLAR ---
SERIAL_PORT = '/dev/cu.usbserial-120'  
BAUD_RATE = 115200
HEDEF_PAKET_SAYISI = 150

def veri_kaydet():
    ortam = input("Ortam kodu girin (A: Koridor-LOS, B: Ofis-NLOS, C: DuvarArkasi-AgirNLOS): ").strip().upper()
    oturum = input("Oturum numarasi girin (1 veya 2): ").strip()
    mesafe = input("Olculen mesafeyi metre olarak girin (orn: 0.5, 1.0, 2.5): ").strip()

    dosya_adi = f"veriler/Ortam_{ortam}_Oturum_{oturum}_Mesafe_{mesafe}m.csv"
    os.makedirs("veriler", exist_ok=True)

    print(f"\n[{SERIAL_PORT}] baglantisi kuruluyor...")
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=2)
        time.sleep(2)  # ESP32 resetlenmesi icin kisa bekleme
        ser.reset_input_buffer()
    except Exception as e:
        print(f"HATA: Port acilamadi! Arduino Serial Monitor kapali mi ve port adi dogru mu kontrol edin.\nDetay: {e}")
        return

    print(f"Kayit basladi! Hedef: {HEDEF_PAKET_SAYISI} paket. Veri bekleniyor...\n")
    
    toplanan = 0
    son_veri_zamani = time.time()

    with open(dosya_adi, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Ortam", "Oturum", "Gercek_Mesafe_m", "Timestamp_ms", "RSSI_dBm"])

        while toplanan < HEDEF_PAKET_SAYISI:
            try:
                line = ser.readline().decode('utf-8', errors='ignore').strip()
                if "," in line and not line.startswith("Timestamp"):
                    parts = line.split(",")
                    if len(parts) == 2 and parts[0].isdigit():
                        ts, rssi = parts[0], parts[1]
                        writer.writerow([ortam, oturum, mesafe, ts, rssi])
                        toplanan += 1
                        son_veri_zamani = time.time()

                        # Ilk 5 paketi aninda yazdir (baglanti dogrulamasi)
                        if toplanan <= 5:
                            print(f"  [Canli Akis {toplanan}/5] Zaman: {ts} ms | RSSI: {rssi} dBm")
                        # Sonrasinda her 25 pakette bir ilerleme goster
                        elif toplanan % 25 == 0:
                            print(f"  Ilerleme: {toplanan} / {HEDEF_PAKET_SAYISI} paket | Son RSSI: {rssi} dBm")
                else:
                    # 5 saniye boyunca hic gecerli paket gelmezse uyar
                    if time.time() - son_veri_zamani > 5:
                        print("  [UYARI] 5 saniyedir veri gelmiyor! Verici gucunu veya mesafeyi kontrol edin...")
                        son_veri_zamani = time.time()
            except Exception: 
                continue

    ser.close()
    print(f"\nTAMAMLANDI! Veriler '{dosya_adi}' dosyasina kaydedildi.\n")

if __name__ == "__main__":
    veri_kaydet()
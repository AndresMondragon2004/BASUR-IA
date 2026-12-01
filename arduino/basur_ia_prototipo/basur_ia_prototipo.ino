/*
 * basur_ia_prototipo.ino — Proyecto BASUR-IA (Prototipo de escritorio)
 * Placa: Arduino Uno
 *
 * Conexiones:
 *   - Servo 1 (Selector de bote / giro 6 posiciones): Pin D9
 *   - Servo 2 (Compuerta / piso basculante):          Pin D10
 *   - Sensor IR de presencia (opcional):              Pin D2 (OUT)
 *   - LED Verde    (Listo):                           Pin D5 (con resistencia 220-330 ohm)
 *   - LED Amarillo (Clasificando / moviendo):         Pin D6 (con resistencia 220-330 ohm)
 *   - LED Rojo     (Otros / alerta / ocupado):        Pin D7 (con resistencia 220-330 ohm)
 *
 * Protocolo Serial (115200 baud):
 *   Arduino -> PC:
 *     READY       : Arduino iniciado y en posicion Home
 *     OBJETO      : El sensor IR detecto un residuo en la cabina
 *     DONE:<id>   : Termino de depositar en el bote <id> y regreso a Home
 *
 *   PC -> Arduino:
 *     '1' -> PET        (15 deg)
 *     '2' -> Latas      (45 deg)
 *     '3' -> Papel      (75 deg)
 *     '4' -> Organica   (105 deg)
 *     '5' -> Inorganica (135 deg)
 *     '6' -> Otros      (165 deg)
 *     'T' -> Prueba rapida de movimiento de ambos servos
 */

#include <Servo.h>

// Pines
const int PIN_SERVO_GIRO      = 9;
const int PIN_SERVO_COMPUERTA = 10;
const int PIN_SENSOR_IR       = 2;
const int PIN_LED_VERDE       = 5;
const int PIN_LED_AMARILLO    = 6;
const int PIN_LED_ROJO        = 7;

// Si tu sensor IR manda LOW cuando detecta objeto (la mayoria de modulos FC-51), deja true.
// Si manda HIGH al detectar, cambia a false.
const bool IR_ACTIVO_EN_LOW = true;
// Pon en false si todavia no conectas el sensor IR (evita disparos falsos por pin flotante)
const bool USAR_SENSOR_IR   = true;

// Angulos de servos (ajustables a tu maqueta)
const int ANGULO_HOME            = 90;
const int ANGULO_COMPUERTA_CERR  = 0;
const int ANGULO_COMPUERTA_ABIER = 95;

// 6 posiciones dentro de 0-180 grados para servo de prueba:
// Indice 0..5 -> Botes 1..6 (PET, Latas, Papel, Organica, Inorganica, Otros)
const int ANGULOS_BOTES[6] = {15, 45, 75, 105, 135, 165};

Servo servoGiro;
Servo servoCompuerta;

bool ocupado = false;
unsigned long ultimoDisparoIR = 0;
const unsigned long COOLDOWN_IR_MS = 4000; // Espera 4s entre detecciones del IR

void setSemaforo(bool verde, bool amarillo, bool rojo) {
  digitalWrite(PIN_LED_VERDE, verde ? HIGH : LOW);
  digitalWrite(PIN_LED_AMARILLO, amarillo ? HIGH : LOW);
  digitalWrite(PIN_LED_ROJO, rojo ? HIGH : LOW);
}

void moverSuave(Servo &srv, int desde, int hasta, int pasoMs = 10) {
  if (desde == hasta) return;
  int inc = (hasta > desde) ? 1 : -1;
  for (int pos = desde; pos != hasta; pos += inc) {
    srv.write(pos);
    delay(pasoMs);
  }
  srv.write(hasta);
}

void clasificarEnBote(int boteId) {
  if (boteId < 1 || boteId > 6) return;
  ocupado = true;

  // Si es Otros (6), encender Amarillo + Rojo; si no, solo Amarillo
  if (boteId == 6) {
    setSemaforo(false, true, true);
  } else {
    setSemaforo(false, true, false);
  }

  int anguloDestino = ANGULOS_BOTES[boteId - 1];

  // 1. Girar primero el selector (un servo a la vez para no saturar el USB)
  moverSuave(servoGiro, ANGULO_HOME, anguloDestino, 10);
  delay(250);

  // 2. Abrir compuerta para soltar residuo
  moverSuave(servoCompuerta, ANGULO_COMPUERTA_CERR, ANGULO_COMPUERTA_ABIER, 8);
  delay(900);

  // 3. Cerrar compuerta
  moverSuave(servoCompuerta, ANGULO_COMPUERTA_ABIER, ANGULO_COMPUERTA_CERR, 8);
  delay(200);

  // 4. Regresar selector a Home
  moverSuave(servoGiro, anguloDestino, ANGULO_HOME, 10);
  delay(150);

  setSemaforo(true, false, false);
  ocupado = false;
  ultimoDisparoIR = millis();

  Serial.print("DONE:");
  Serial.println(boteId);
}

void pruebaServos() {
  ocupado = true;
  setSemaforo(false, true, false);
  moverSuave(servoGiro, ANGULO_HOME, 30, 8);
  delay(200);
  moverSuave(servoGiro, 30, 150, 8);
  delay(200);
  moverSuave(servoGiro, 150, ANGULO_HOME, 8);
  delay(200);
  moverSuave(servoCompuerta, ANGULO_COMPUERTA_CERR, ANGULO_COMPUERTA_ABIER, 8);
  delay(400);
  moverSuave(servoCompuerta, ANGULO_COMPUERTA_ABIER, ANGULO_COMPUERTA_CERR, 8);
  setSemaforo(true, false, false);
  ocupado = false;
  Serial.println("TEST_OK");
}

void setup() {
  Serial.begin(115200);

  pinMode(PIN_LED_VERDE, OUTPUT);
  pinMode(PIN_LED_AMARILLO, OUTPUT);
  pinMode(PIN_LED_ROJO, OUTPUT);
  pinMode(PIN_SENSOR_IR, INPUT_PULLUP);

  // Secuencia visual de arranque
  setSemaforo(true, true, true);
  servoGiro.attach(PIN_SERVO_GIRO);
  servoCompuerta.attach(PIN_SERVO_COMPUERTA);

  servoGiro.write(ANGULO_HOME);
  delay(300);
  servoCompuerta.write(ANGULO_COMPUERTA_CERR);
  delay(300);

  setSemaforo(true, false, false);
  Serial.println("READY");
}

void loop() {
  // 1. Escuchar comandos desde Python (PC)
  if (Serial.available() > 0) {
    char cmd = Serial.read();
    if (cmd >= '1' && cmd <= '6') {
      clasificarEnBote(cmd - '0');
    } else if (cmd == 'T' || cmd == 't') {
      pruebaServos();
    }
  }

  // 2. Revisar sensor IR si esta habilitado y no estamos ocupados
  if (USAR_SENSOR_IR && !ocupado) {
    int lectura = digitalRead(PIN_SENSOR_IR);
    bool detectado = IR_ACTIVO_EN_LOW ? (lectura == LOW) : (lectura == HIGH);
    if (detectado && (millis() - ultimoDisparoIR > COOLDOWN_IR_MS)) {
      // Pequeno antirrebote de 120 ms
      delay(120);
      int confirm = digitalRead(PIN_SENSOR_IR);
      bool sigueAhi = IR_ACTIVO_EN_LOW ? (confirm == LOW) : (confirm == HIGH);
      if (sigueAhi) {
        ultimoDisparoIR = millis();
        setSemaforo(false, true, false); // Amarillo mientras la PC clasifica
        Serial.println("OBJETO");
      }
    }
  }
}

from __future__ import annotations


class GPIOAlertSink:
    def __init__(self, enabled: bool, led_pin: int, buzzer_pin: int) -> None:
        self.enabled = enabled
        self.led_pin = led_pin
        self.buzzer_pin = buzzer_pin
        self._gpio = None

        if not enabled:
            return

        try:
            import RPi.GPIO as GPIO
        except ImportError:
            self.enabled = False
            return

        self._gpio = GPIO
        GPIO.setmode(GPIO.BCM)
        GPIO.setup(led_pin, GPIO.OUT)
        GPIO.setup(buzzer_pin, GPIO.OUT)
        GPIO.output(led_pin, GPIO.LOW)
        GPIO.output(buzzer_pin, GPIO.LOW)

    def set_alert(self, active: bool) -> None:
        if not self.enabled or self._gpio is None:
            return
        state = self._gpio.HIGH if active else self._gpio.LOW
        self._gpio.output(self.led_pin, state)
        self._gpio.output(self.buzzer_pin, state)

    def cleanup(self) -> None:
        if not self.enabled or self._gpio is None:
            return
        self._gpio.output(self.led_pin, self._gpio.LOW)
        self._gpio.output(self.buzzer_pin, self._gpio.LOW)
        self._gpio.cleanup()


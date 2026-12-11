export class VoiceEngine {
  constructor({ onTranscript, onStateChange, onError }) {
    this.onTranscript = onTranscript;
    this.onStateChange = onStateChange;
    this.onError = onError;
    this.isListening = false;
    this.isSpeaking = false;
    this.wakeWordEnabled = false;
    this._manualStop = false;

    const SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition || null;
    this.recognition = SpeechRecognition ? new SpeechRecognition() : null;

    if (this.recognition) {
      this.recognition.lang = "en-US";
      this.recognition.interimResults = false;
      this.recognition.maxAlternatives = 1;

      this.recognition.onstart = () => {
        this.isListening = true;
        this.onStateChange(this.wakeWordEnabled ? "wake_listening" : "listening");
      };
      this.recognition.onresult = (event) => {
        const lastIdx = event.results.length - 1;
        const transcript = (event.results?.[lastIdx]?.[0]?.transcript || "").trim();
        if (!transcript) return;

        if (this.wakeWordEnabled) {
          const match = transcript.match(/\bjarvis\b[,:\s]*(.*)/i);
          if (match) {
            const command = (match[1] || "").trim();
            if (command) {
              this.onTranscript(command);
            }
          }
          return;
        }
        this.onTranscript(transcript);
      };
      this.recognition.onerror = (event) => {
        this.isListening = false;
        if (this.wakeWordEnabled && event.error === "no-speech") {
          return;
        }
        this.onError(`Voice recognition error: ${event.error}`);
      };
      this.recognition.onend = () => {
        this.isListening = false;
        if (this.wakeWordEnabled && !this._manualStop && !this.isSpeaking) {
          setTimeout(() => {
            if (this.wakeWordEnabled && !this.isListening && !this.isSpeaking) {
              try {
                this.recognition.start();
              } catch {
                // ignore restart race
              }
            }
          }, 350);
          return;
        }
        this.onStateChange("idle");
      };
    }
  }

  isSttSupported() {
    return Boolean(this.recognition);
  }

  setWakeWordMode(enabled) {
    if (!this.recognition) {
      if (enabled) {
        this.onError(
          "Wake-word mode requires Browser Speech Recognition (Chrome or Edge)."
        );
      }
      return false;
    }
    this.wakeWordEnabled = Boolean(enabled);
    this.recognition.continuous = this.wakeWordEnabled;
    if (this.wakeWordEnabled) {
      this._manualStop = false;
      if (!this.isListening && !this.isSpeaking) {
        try {
          this.recognition.start();
        } catch {
          // already started
        }
      }
    } else {
      this._manualStop = true;
      if (this.isListening) {
        this.recognition.stop();
      }
    }
    return true;
  }

  toggleListening() {
    if (!this.recognition) {
      this.onError(
        "Browser Speech Recognition is not supported in this browser. Use text input or Chrome/Edge."
      );
      return;
    }
    if (this.isListening) {
      this._manualStop = true;
      this.recognition.stop();
    } else {
      this._manualStop = false;
      this.stopSpeaking();
      this.recognition.continuous = this.wakeWordEnabled;
      this.recognition.start();
    }
  }

  speak(text, onDone) {
    if (!("speechSynthesis" in window) || !text) {
      if (onDone) onDone();
      return;
    }
    this.stopSpeaking();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 1.02;
    utterance.pitch = 0.96;
    utterance.onstart = () => {
      this.isSpeaking = true;
      this.onStateChange("speaking");
    };
    utterance.onend = () => {
      this.isSpeaking = false;
      this.onStateChange("idle");
      if (this.wakeWordEnabled && this.recognition && !this.isListening) {
        try {
          this.recognition.start();
        } catch {
          // ignore
        }
      }
      if (onDone) onDone();
    };
    utterance.onerror = () => {
      this.isSpeaking = false;
      this.onStateChange("idle");
      if (onDone) onDone();
    };
    window.speechSynthesis.speak(utterance);
  }

  stopSpeaking() {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    this.isSpeaking = false;
  }
}

# src/capture/device_manager.py

import pyaudio


class AudioDeviceManager:
    def __init__(self):
        self.p = pyaudio.PyAudio()

    def list_devices(self):
        """List all available audio input devices"""
        devices = []
        for i in range(self.p.get_device_count()):
            device_info = self.p.get_device_info_by_index(i)
            if device_info['maxInputChannels'] > 0:  # Only input devices
                devices.append({
                    'index': i,
                    'name': device_info['name'],
                    'channels': device_info['maxInputChannels'],
                    'sample_rate': int(device_info['defaultSampleRate']),
                    'latency': device_info['defaultHighInputLatency']
                })
                print(f"Device {i}: {device_info['name']} - {device_info['maxInputChannels']} channels")
        return devices

    def get_default_input_device(self):
        """Get default microphone"""
        try:
            default_device = self.p.get_default_input_device_info()
            return {
                'index': default_device['index'],
                'name': default_device['name'],
                'channels': default_device['maxInputChannels']
            }
        except:
            return None

    def select_device(self, device_index=None):
        """Select specific device or return default"""
        if device_index is not None:
            return device_index
        default = self.get_default_input_device()
        if default:
            return default['index']
        else:
            # Return first available input device
            devices = self.list_devices()
            return devices[0]['index'] if devices else None

    def __del__(self):
        self.p.terminate()
import pytest

from conftest import dd

DEVICES = [
    {"name": "HDA Intel PCH: ALC257 Analog (hw:0,0)", "max_input_channels": 2},
    {"name": "HDMI 0", "max_input_channels": 0},
    {"name": "HD Pro Webcam C920", "max_input_channels": 2},
    {"name": "pipewire", "max_input_channels": 64},
    {"name": "default", "max_input_channels": 64},
]


def fake_query(device=None, kind=None):
    if kind == "input":
        return DEVICES[4]
    if device is None:
        return DEVICES
    if not 0 <= device < len(DEVICES):
        raise ValueError(f"Error querying device {device}")
    return DEVICES[device]


def resolve(device):
    return dd.resolve_input_device(device, query=fake_query)


class TestResolveInputDevice:
    def test_default(self):
        assert resolve(None) == (None, "default")

    def test_substring_case_insensitive(self):
        assert resolve("c920") == (2, "HD Pro Webcam C920")

    def test_exact_name_beats_substring(self):
        # "pipewire" is also a substring of "pipewire monitor"; exact must win
        DEVICES.append({"name": "pipewire monitor", "max_input_channels": 2})
        try:
            assert resolve("PipeWire") == (3, "pipewire")
        finally:
            DEVICES.pop()

    def test_ambiguous_substring_names_matches(self):
        with pytest.raises(dd.AudioDeviceError, match="more than one") as e:
            resolve("HD")
        assert "C920" in str(e.value) and "HDMI" not in str(e.value)  # outputs excluded

    def test_no_match_lists_inputs(self):
        with pytest.raises(dd.AudioDeviceError, match="inputs are"):
            resolve("airpods")

    def test_index(self):
        assert resolve(2) == (2, "HD Pro Webcam C920")

    def test_output_only_index_rejected(self):
        with pytest.raises(dd.AudioDeviceError, match="no input channels"):
            resolve(1)

    def test_bad_index(self):
        with pytest.raises(dd.AudioDeviceError):
            resolve(42)


class TestParseDeviceSetting:
    @pytest.mark.parametrize("value,expected", [
        (None, None), ("", None), ("default", None), ("None", None),
        ("3", 3), (3, 3), (" C920 ", "C920"),
    ])
    def test_values(self, value, expected):
        assert dd.parse_device_setting(value) == expected


class TestMicProblem:
    def test_healthy(self):
        assert dd.mic_problem(elapsed=10, since_audio=0.01, peak=0.2, got_audio=True) is None

    def test_quiet_but_real_mic_is_fine(self):
        assert dd.mic_problem(elapsed=10, since_audio=0.01, peak=0.004, got_audio=True) is None

    def test_no_callbacks(self):
        msg = dd.mic_problem(elapsed=4, since_audio=4, peak=0, got_audio=False, device_name="C920")
        assert "no audio" in msg and "C920" in msg

    def test_stalled_after_starting(self):
        assert "no audio" in dd.mic_problem(elapsed=20, since_audio=5, peak=0.3, got_audio=True)

    def test_digital_silence(self):
        assert "silent" in dd.mic_problem(elapsed=4, since_audio=0.01, peak=0.0, got_audio=True)

    def test_digital_silence_not_reported_too_early(self):
        assert dd.mic_problem(elapsed=1, since_audio=0.01, peak=0.0, got_audio=True) is None

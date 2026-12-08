import torch
import numpy as np

from ml4gw.gw import compute_observed_strain, get_ifo_geometry
from ml4gw.waveforms import (
    MultiSineGaussian,
    IMRPhenomPv2,
    Gaussian,
    GenerateString,
    WhiteNoiseBurst
)

from transforms import hrrs_value

def torch_device():
    # the current CUDA device, so it also works when each process uses its own GPU
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _param_to(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, np.ndarray):
        # e.g. LAL_BBHPrior's f_ref = array([20.]): numpy can't mix with CUDA tensors
        if value.size == 1:
            return value.item()
        return torch.as_tensor(value, device=device)
    return value


def _prepare_on_device(
    batch_size, prior, waveform, loader, ifos, parameters, ra, dec, device
):
    """Sample on the CPU (keeps the random stream unchanged), then move the
    parameters, sky angles, detector geometry and the waveform module to device."""
    if device is None:
        device = torch_device()
    tensors, vertices = get_ifo_geometry(*ifos)
    if parameters is None:
        parameters = prior.sample(batch_size) # dict[str, torch.tensor]
    # a new dict: also stops the prior's internal dict from being shared
    parameters = {k: _param_to(v, device) for k, v in parameters.items()}
    if ra is None:
        ra = loader.ra_prior.sample((batch_size,))
    if dec is None:
        dec = loader.dec_prior.sample((batch_size,))
    if isinstance(waveform, torch.nn.Module):
        waveform.to(device)
    return parameters, ra.to(device), dec.to(device), tensors.to(device), vertices.to(device), device


def generate_waveforms_standard(
    batch_size,
    prior,
    waveform,
    loader,
    config,
    ifos,
    parameters=None,
    ra=None,
    dec=None,
    device=None
):
    # The type control of this sampling isn't working correctly
    # Check the type with KinkkinkBBC f_high = Conston(2048)
    parameters, ra, dec, tensors, vertices, device = _prepare_on_device(
        batch_size, prior, waveform, loader, ifos, parameters, ra, dec, device
    )
    phic = loader.phic_prior.sample((batch_size,)).to(device)

    cross, plus = waveform(**parameters)
    hrss = hrrs_value(plus, cross, dt=1.0/config['sample_rate'])

    # compute detector responses
    responses = compute_observed_strain(
        dec,
        phic,
        ra,
        tensors,
        vertices,
        config['sample_rate'],
        cross=cross.float(),
        plus=plus.float()
    )

    return responses, parameters, ra, dec, phic, hrss

def generate_waveforms_bbh(
    batch_size,
    prior,
    waveform,
    loader,
    config,
    ifos,
    parameters=None,
    ra=None,
    dec=None,
    device=None
):
    parameters, ra, dec, tensors, vertices, device = _prepare_on_device(
        batch_size, prior, waveform, loader, ifos, parameters, ra, dec, device
    )

    cross, plus = waveform(**parameters)
    cross, plus = torch.fft.irfft(cross), torch.fft.irfft(plus)
    # Normalization
    cross *= config['sample_rate']
    plus *= config['sample_rate']

    # roll the waveforms to join
    # the coalescence and ringdown
    ringdown_size = int(config['ringdown_duration'] * config['sample_rate'])
    cross = torch.roll(cross, -ringdown_size, dims=-1)
    plus = torch.roll(plus, -ringdown_size, dims=-1)
    hrss = hrrs_value(plus,cross)

    # compute detector responses
    responses = compute_observed_strain(
        # parameters['dec'],
        dec,
        parameters['phic'], # psi
        # parameters['ra'],
        ra,
        tensors,
        vertices,
        config['sample_rate'],
        cross=cross.float(),
        plus=plus.float()
    )

    return responses, parameters, ra, dec, parameters['phic'], hrss



class FakeGlitchWaveform:
    def __init__(self,config,selected_signals=None):
        sample_rate = config['sample_rate']
        duration = config['fduration'] + config['kernel_length']
        all_wfs = {
            "MultiSineGaussian":MultiSineGaussian(sample_rate=sample_rate,duration=duration),
            "BBH":IMRPhenomPv2(),
            "Gaussian":Gaussian(sample_rate=sample_rate,duration=duration),
            "Cusp":GenerateString(sample_rate=sample_rate),
            "Kink":GenerateString(sample_rate=sample_rate),
            "Kinkkink":GenerateString(sample_rate=sample_rate),
            "WhiteNoiseBurst":WhiteNoiseBurst(sample_rate=sample_rate,duration=duration),
            "CCSN":WhiteNoiseBurst(sample_rate=sample_rate,duration=duration) # dummy value, not used for CCSN. we use Andy's custom implementation
        }
        if selected_signals is None:
            self.selected_signals = all_wfs.keys()
        else:
            self.selected_signals = selected_signals
        self.waveforms = {}
        for s in self.selected_signals:
            self.waveforms[s] = all_wfs[s]

class FakeGlitchMaker:
    def __init__(self, config, signals):
        self.prior = FakeGlitchPrior(selected_signals=signals)
        self.waveform = FakeGlitchWaveform(config,selected_signals=signals)
        self.config = config
        self.signals = self.prior.selected_signals

    def generate_waveforms(self,batch_size,loader,ifos):
        num_per = self.prior.num_per_signal(batch_size)
        all_responses = []
        all_params = []
        all_ras = []
        all_decs = []
        all_phics = []
        for i in range(len(self.signals)):
            signal_class = self.signals[i]
            num = num_per[i]
            prior = self.prior.selected_priors[signal_class]
            waveform = self.waveform.waveforms[signal_class]
            if signal_class == 'BBH':
                responses, params, ra, dec, phic, _ = generate_waveforms_bbh(
                    num,
                    prior,
                    waveform,
                    loader,
                    self.config,
                    ifos,
                    parameters=None,
                    ra=None,
                    dec=None
                )
            elif signal_class == "CCSN":
                responses, dec, phic, _ = loader.generate_waveforms_ccsn(
                    total_counts=num,
                    device=torch_device(),
                )
                params, ra = None, None
            else:
                responses, params, ra, dec, phic, _ = generate_waveforms_standard(
                    num,
                    prior,
                    waveform,
                    loader,
                    self.config,
                    ifos,
                    parameters=None,
                    ra=None,
                    dec=None
                )
            all_responses.append(responses)
            all_params.append(params)
            all_ras.append(ra)
            all_decs.append(dec)
            all_phics.append(phic)
        return all_responses, all_params, all_ras, all_decs, all_phics

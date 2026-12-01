import torch 
from raygun.modelv2.raygun import Raygun as RaygunV2
from raygun.modelv2.ltraygun import RaygunLightning
from raygun.modelv2.esmdecoder import DecoderBlock
from esm.pretrained import esm2_t33_650M_UR50D

esmtokens = {'<cls>': 0, '<pad>': 1, '<eos>': 2, '<unk>': 3, 'L': 4, 'A': 5, 'G': 6, 'V': 7, 'S': 8, 'E': 9, 'R': 10, 'T': 11, 'I': 12, 'D': 13, 'P': 14, 'K': 15, 'Q': 16, 'N': 17, 'F': 18, 'Y': 19, 'M': 20, 'H': 21, 'W': 22, 'C': 23, 'X': 24, 'B': 25, 'U': 26, 'Z': 27, 'O': 28, '.': 29, '-': 30, '<null_1>': 31, '<mask>': 32}

def pretrained_uniref50_95000_750M(pretrained=True, progress=True):
    global esmtokens
    
    from raygun.old_modelv1.raygun import Raygun as RaygunV1
    url = "https://zenodo.org/records/14031281/files/raygun-pretrained.sav?download=1"
    
    ## OLDER version "https://zenodo.org/records/13328458/files/raygun-pretrained.sav?download=1". The new link could be loaded into CPU
    if not pretrained:
        raise ValueError("pretrained=False is not supported: this entry point only "
                         "serves the published 750M checkpoint.")
    if pretrained:
        checkpoint = torch.hub.load_state_dict_from_url(url, progress=progress,
                                                       map_location = torch.device("cpu"))
        hyparams = checkpoint["model_hyperparams"]
        hyparams["esm_alphabet"] = esmtokens
        model = RaygunV1(dim = hyparams["dim"],
                      convkernel = hyparams["convkernel"],
                      numencoders = hyparams["numencoders"],
                      numdecoders = hyparams["numdecoders"],
                      reduction = hyparams["reduction"],
                      nhead = hyparams["nhead"],
                      esm_alphabet = esmtokens)
        model.load_pretrained(checkpoint)
        esmembtotokdecoder = model.esmdecoder
        del checkpoint["model_state"]
    return model, esmembtotokdecoder, hyparams


ESMDECODERURL = "https://zenodo.org/records/15447367/files/esm-decoder.sav?download=1"


def _load_v2(rayurl, progress=True):
    """
    Shared loader for the v2 torch.hub entry points.

    Delegates model construction to `raygun.pretrained.load_raymodel`, which
    builds the ESM-2 650M model that `RaygunLightning` requires as its second
    positional argument.
    """
    from raygun.pretrained import load_raymodel

    hyparams      = {"numencoders" : 12,
                     "numdecoders" : 12,
                     "dim"         : 1280,
                     "dropout"     : 0.1,
                     "reduction"   : 50,
                     "activation"  : "gelu"}
    checkpoint    = torch.hub.load_state_dict_from_url(rayurl, progress=progress,
                                                   map_location = torch.device("cpu"))
    rayltmodule   = load_raymodel(checkpoint, fixed_batching=False,
                                  num_encoders=hyparams["numencoders"],
                                  num_decoders=hyparams["numdecoders"])
    del checkpoint

    esmdecoder    = DecoderBlock(dim = 1280,
                                 nhead = 20)
    deccheckpoint = torch.hub.load_state_dict_from_url(ESMDECODERURL, progress=progress,
                                                   map_location = torch.device("cpu"))
    esmdecoder.load_state_dict(deccheckpoint["model_state"])
    del deccheckpoint
    return rayltmodule, esmdecoder, hyparams


def pretrained_uniref50_2_2mil_800M(pretrained=True, progress=True):
    if not pretrained:
        raise ValueError("pretrained=False is not supported: this entry point only "
                         "serves the published 2.2M checkpoint.")
    return _load_v2("https://zenodo.org/records/15447158/files/model-may-16.ckpt?download=1",
                    progress=progress)

def pretrained_uniref50_4_4mil_800M(pretrained=True, progress=True):
    if not pretrained:
        raise ValueError("pretrained=False is not supported: this entry point only "
                         "serves the published 4.4M checkpoint.")
    return _load_v2("https://zenodo.org/records/15578824/files/may30-chkpoint-trained-on-4.4m.ckpt?download=1",
                    progress=progress)
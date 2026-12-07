import os
import pickle as pkl
import warnings
from dataclasses import dataclass

import hyperspy.api as hs
import matplotlib.pyplot as plt
import numpy as np
import pyEELSMODEL.api as em
from pyEELSMODEL.components.CLedge.kohl_coreloss_edgecombined import (
    KohlLossEdgeCombined,
)
from pyEELSMODEL.components.gdoslin import GDOSLin
from pyEELSMODEL.components.linear_background import LinearBG
from pyEELSMODEL.components.MScatter.mscatterfft import MscatterFFT
from pyEELSMODEL.fitters.linear_fitter import LinearFitter
from tqdm import tqdm

from ..utils import moving_average, norm


def we_smooth(array, lmbda=1e2, order=2):
    """
    Perform Whittaker-Eilers smoothing on a 1D array

    Parameters
    ----------
    array : array

    lmbda : float
            Smoothing coefficient.
             (Default value = 1e2)
    order : int
            Smoothing order
             (Default value = 2)

    Returns
    -------
    array
            The smoothed array

    """
    try:
        from whittaker_eilers import WhittakerSmoother
    except ImportError:
        raise ImportError(
            "WhittakerSmoother is required for EML processing. "
            "Please install it using: pip install 'EELSNMF[EML]'"
        )

    whittaker_smoother = WhittakerSmoother(
        lmbda=lmbda, order=order, data_length=array.shape[-1]
    )
    smoothed_data = whittaker_smoother.smooth(array)
    return np.array(smoothed_data)


class EML_Processing:
    """Class to manage the analysis of data from EML lab."""

    def __init__(self, sh = None, sl= None, **kwargs):
        """Parameters
        ---------------
        sh : Core-loss spectrum image
        sl : Low-Loss spectrum image
        params : Parameters for pyEELSMODEL"""
        self.core_loss = sh
        self.low_loss = sl

        # Default parameters
        self.n_bins = 1000
        self.despiked = False
        self.pre_e = 3
        self.ewidth = 50
        self.degree = 100
        self.long_despike = 10
        self.interpolationtype = "cubic"
        self.fit_method = "ols"
        self.n_background = 3

        self.zlp_aligned = False
        self.despiked = False
        self.denoise_applied = False
        self.deconvolution_applied = False
        self.deconvolved_edge = []
        if kwargs:
            for key, value in kwargs.items():
                setattr(self, key, value)

    def save_results(self, dirname, metadata_average_s=None):
        """

        Parameters
        ----------
        dirname : str

        metadata_average_s :
                metadata to add to self.average_spectrum_excluding_vacuum_signal
                 (Default value = None)

        Returns
        -------

        """

        os.makedirs(dirname, exist_ok=True)

        if self.despiked:
            self.core_loss_despiked.save(
                os.path.join(dirname, "core_loss_despiked.hspy"), overwrite=True
            )

        if self.deconvolution_applied:
            for i in self.deconvolved_edge:
                i.save(
                    os.path.join(
                        dirname, f"edge_deconvolved_{i.process_save_label}.hspy"
                    ),
                    overwrite=True,
                )

        if hasattr(self, "mask_vacuum"):
            np.save(os.path.join(dirname, "mask_vacuum.npy"), self.mask_vacuum)
            for i in self.deconvolved_edge:
                self.average_spectrum_excluding_vacuum(i, self.mask_vacuum)
                self.average_spectrum_excluding_vacuum_signal.metadata.Analysis = str(
                    metadata_average_s
                )
                self.average_spectrum_excluding_vacuum_signal.save(
                    os.path.join(
                        dirname,
                        f"average_spectrum_no_vacuum{i.process_save_label}.hspy",
                    ),
                    overwrite=True,
                )

        with open(os.path.join(dirname, "pyEELSMODEL_fit.pkl"), "wb") as f:
            pkl.dump(self.fit, f)

    def zlp_align(self):
        """
        Aligns self.low_loss and self.core_loss by the position of ZLP.
        """

        self.low_loss.align_zero_loss_peak(also_align=[self.core_loss])
        if (
            self.low_loss.data.shape[-1] % 2 == 1
        ):  # pyEELSMODEL has problem with spectra with odd number of channels ((internal anger))
            self.low_loss = self.low_loss.isig[:-1]
            self.core_loss = self.core_loss.isig[: self.low_loss.data.shape[-1]]
        self.zlp_aligned = True

    def despike(self, si, threshold="auto"):
        """
        Removes X-ray spikes in the data. It stores the despiked dataset in self.core_loss_despiked.

        Parameters
        ----------
        si : which SI to perform it. Eg self.core_loss

        threshold : float or "auto"
                 (Default value = "auto")


        """
        self.core_loss_despiked = si.deepcopy()
        fomd = fom(si.data + 100)  # (abs(dif)/si.data.sum(-1)[:,:,np.newaxis])

        if threshold == "auto":
            # dif = np.diff(si.data)

            # fom/=fom.sum(-1)[:,:,np.newaxis]

            fomd = np.nan_to_num(fomd, nan=0.0, posinf=0.0, neginf=0.0)
            his, bins = np.histogram(fomd.ravel(), bins=self.n_bins)
            j = (
                si.estimate_elbow_position(
                    explained_variance_ratio=his * 100 / his.sum(), max_points=len(his)
                )
                - 1
            )
            self.threshold = bins[j]
        else:
            self.threshold = threshold

        mask = fomd > self.threshold

        mask = expand_mask(mask)
        mask = expand_mask(mask)  # 2px margin

        kill_channels_from_mask(mask, self.core_loss_despiked)

        mask = self.core_loss_despiked.data < 0
        if mask.sum() > 15000:  # to many spikes, something is off
            self.core_loss_despiked.data[mask] = 0
        else:
            kill_channels_from_mask(mask, self.core_loss_despiked)
            mask = self.core_loss_despiked.data < 0
            self.core_loss_despiked.data[mask] = 0

        mask = self.core_loss_despiked.data < 0
        self.core_loss_despiked.data[mask] = 0
        self.despiked = True

        if self.long_despike > 1:
            count_lim = self.long_despike
            self.long_despike = 0
            long_despike(self, count_lim=count_lim)

    def create_denoised(self):
        """Applies automated PCA denoising"""
        if self.despiked:
            self.core_loss_despiked.decomposition(True)
            self.denoised = self.core_loss_despiked.get_decomposition_model(
                self.core_loss_despiked.estimate_elbow_position()
            )

        else:
            self.core_loss.decomposition()
            self.denoised = self.core_loss.decomposition(
                self.core_loss.estimate_elbow_position()
            )

        self.denoise_applied = True

    def create_pyeels_fit(self, use="denoised"):
        """
        Creates the pyeels fit for the selected datase in "use"
        Parameters
        ----------
        use :{"denoised","despiked","raw"}
                 (Default value = "denoised")


        """
        if use == "denoised":
            data = self.denoised.data
        elif use == "despiked":
            data = self.core_loss_despiked.data
        elif use == "raw":
            data = self.core_loss.data
        else:
            print(' Can only use "denoised", "despiked", "raw"')
            raise AttributeError

        hl = em.MultiSpectrum.from_numpy(
            data, self.core_loss_despiked.axes_manager[-1].axis
        )
        ll = em.MultiSpectrum.from_numpy(
            self.low_loss.data, self.low_loss.axes_manager[-1].axis
        )

        self.hl = hl
        self.ll = ll

        if not hasattr(self, "comp_elements"):
            self.comp_elements = []
            A = 1
            # we have to use edges separately instead of combined
            for elem, edge in zip(self.elements, self.edges):
                comp = KohlLossEdgeCombined(
                    hl.get_spectrumshape(),
                    1,
                    self.E0,
                    self.alpha,
                    self.beta,
                    elem,
                    edge,
                    fast=True,
                )
                for x in comp.xsectionlist:
                    x.cross_section = x.calculate_cross_section()
                # self.comp_elements.extend(comp.xsectionlist)
                self.comp_elements.append(comp)

        self.llcomp = MscatterFFT(
            ll.get_spectrumshape(),
            ll,
            True,
            self.padding_mode_data,
            self.padding_mode_llspectrum,
        )

        if not hasattr(self, "n_background"):
            print("set self.n_background for pyeels Linear BG")

        bg = LinearBG(
            specshape=hl.get_spectrumshape(),
            rlist=np.linspace(1, self.n_background, self.n_background),
        )

        self.comp_fine = []
        # for comp in comp_elements[0]:
        if not hasattr(self, "edges_with_fine_structure"):
            print("Set edges_with_fine_structure attribute")
            return

        for f in self.edges_with_fine_structure:
            element, edge = f
            corresponding = [
                i
                for i in self.comp_elements
                if (i.element == element) and i.edge == edge
            ][0]

            if f in self.edges_with_fine_structure_parameters:
                pre_e = self.edges_with_fine_structure_parameters[f]["pre_e"]
                ewidth = self.edges_with_fine_structure_parameters[f]["ewidth"]
                degree = self.edges_with_fine_structure_parameters[f]["degree"]
                interpolationtype = self.edges_with_fine_structure_parameters[f][
                    "interpolationtype"
                ]
            else:
                pre_e = self.pre_e
                ewidth = self.ewidth
                degree = self.degree
                interpolationtype = self.interpolationtype

            cf = GDOSLin.gdoslin_from_edge(
                hl.get_spectrumshape(),
                corresponding,
                pre_e=pre_e,
                ewidth=ewidth,
                degree=degree,
                interpolationtype=interpolationtype,
            )
            cf.element = element
            cf.edge = edge
            # cf.edge = what to do when multiple edges of the same element in spectrum? is this a problem?
            self.comp_fine.append(cf)

        component_list = [bg] + self.comp_elements + self.comp_fine

        if hasattr(self, "extra_fine_structures"):
            extras = []
            for d in self.extra_fine_structures:
                start = d["start"]
                ewidth = d["ewidth"]
                degree = d["degree"]
                extra_comp = GDOSLin(
                    self.hl.get_spectrumshape(),
                    start,
                    ewidth,
                    degree,
                    interpolationtype=self.interpolationtype,
                )
                extra_comp.element = d["element"]
                extra_comp.edge = d["edge"]
                extras.append(extra_comp)
            component_list += extras

        component_list += [self.llcomp]
        mod = em.Model(hl.get_spectrumshape(), components=component_list)

        self.fit = LinearFitter(hl, mod, method=self.fit_method, use_weights=True)

    def average_spectrum_excluding_vacuum(self, signal, mask=None):
        """

        Parameters
        ----------
        signal :

        mask :
                 (Default value = None)

        Returns
        -------

        """
        if mask is None:
            try:
                import skimage.filters
            except ImportError:
                raise ImportError(
                    "scikit-image is required for Otsu thresholding in average_spectrum_excluding_vacuum. "
                    "Please install scikit-image."
                )
            mask = signal.data.sum(-1) > skimage.filters.threshold_otsu(
                signal.data.sum(-1)
            )
        out = signal.inav[0, 0]
        out.data = signal.data[mask].mean(0)
        self.mask_vacuum = mask
        self.average_spectrum_excluding_vacuum_signal = out
        return out

    def remove_plural_scattering_via_model_fitting(self, element, edges):
        """

        Parameters
        ----------
        element :

        edges :


        Returns
        -------

        """
        if not hasattr(self, "fit"):
            self.create_pyeels_fit()

        print("have you run self.fit.multi_fit()?")
        self.fit.original_llcomp = self.fit.model.components[-1]

        model = [
            i
            for i in self.fit.model.components
            if (check_element(i) == element and check_edge(i) in edges)
        ]
        """tmp = self.fit.model_to_multispectrum_with_comps(model).multidata
								self.fitted_edge = self.core_loss.deepcopy()
								self.fitted_edge.data = tmp"""

        if not hasattr(self, "llcomp_zlp"):
            zlp = self.low_loss.data.copy()
            zlp[:, :, np.invert(self.low_loss.get_zero_loss_peak_mask())] = 0
            ll_zlp = em.MultiSpectrum.from_numpy(
                zlp, self.low_loss.axes_manager[-1].axis
            )
            llcomp_zlp = MscatterFFT(
                ll_zlp.get_spectrumshape(),
                ll_zlp,
                True,
                self.padding_mode_data,
                self.padding_mode_llspectrum,
            )
            self.llcomp_zlp = llcomp_zlp
            self.fit.processing_llcomps = {
                "llcomp": self.llcomp,
                "llcomp_zlp": self.llcomp_zlp,
            }

        self.fit.model.components[-1] = self.llcomp_zlp

        for c in self.fit.model.components:
            if c not in model:
                c.supressed = True
        tmp1 = self.fit.model_to_multispectrum().multidata
        for c in self.fit.model.components:
            c.supressed = False

        deconvolved_edge = self.core_loss.deepcopy()
        deconvolved_edge.data = tmp1
        deconvolved_edge.process_save_label = element + "_" + "_".join(edges)
        self.deconvolved_edge.append(deconvolved_edge)
        self.deconvolution_applied = True
        self.fit.model.components[-1] = self.llcomp

        return deconvolved_edge


def fom(data, n=7):
    """
    Calulate figure of merit to evalute if there is a spike on a given energy channel or not.
    Parameters
    ----------
    data : array

    n : int
            used as moving average window.
             (Default value = 7)

    Returns
    -------
    array

    """
    fom = abs(np.diff(data) / moving_average(data, n)[..., :-1])
    return fom.shape[-1] * fom / fom.sum(-1)[:, :, np.newaxis]


def long_despike(process, dif_lim=0.5, count_lim=10):
    """
    Helper function to apply despiking iteratively.

    Parameters
    ----------
    process : EML.EML_processing

    dif_lim :float
             (Default value = 0.5)
    count_lim : int
             (Default value = 10)

    Returns
    -------

    """
    # Assumes initial despike has already been performed
    t0 = process.threshold
    dif = np.inf
    count = 0
    while dif > dif_lim and count_lim > count:
        count += 1
        process.despike(process.core_loss_despiked)
        dif = t0 - process.threshold
        t0 = process.threshold
        print(f"# Despikes : {count}")


def check_element(comp):
    """

    Parameters
    ----------
    comp :


    Returns
    -------

    """
    if hasattr(comp, "element"):
        return comp.element
    else:
        return None


def check_edge(comp):
    """

    Parameters
    ----------
    comp :


    Returns
    -------

    """
    if hasattr(comp, "edge"):
        return comp.edge
    else:
        return None


def kill_channel(signal, coord):
    """

    Parameters
    ----------
    signal :

    coord :


    Returns
    -------

    """
    x, y, e = coord
    if e == 0:
        signal.data[x, y, e] = signal.data[x, y, e + 1]
    elif e == signal.data.shape[-1] - 1:
        signal.data[x, y, e] = signal.data[x, y, e - 1]
    else:
        signal.data[x, y, e] = (signal.data[x, y, e - 1] + signal.data[x, y, e + 1]) / 2


def kill_channel_range(signal, coord_range):
    """

    Parameters
    ----------
    signal :

    coord_range :


    Returns
    -------

    """
    x, y, er = coord_range
    ei, ef = er
    if ei == ef:
        kill_channel(signal, [x, y, ei])

    else:
        # check ranges:
        if ei - 1 < 0:
            e_intp_i = ei
            I_intp_i = signal.data[x, y, ef + 1]
        else:
            e_intp_i = ei - 1
            I_intp_i = signal.data[x, y, ei - 1]

        if ef + 1 > signal.data.shape[-1] - 1:
            e_intp_f = ei
            I_intp_f = signal.data[x, y, ei - 1]
        else:
            e_intp_f = ef + 1
            I_intp_f = signal.data[x, y, ef + 1]

        x_intp = np.linspace(e_intp_i, e_intp_f, e_intp_f - e_intp_i + 1)
        I_intp = I_intp_i + ((I_intp_f - I_intp_i) / (e_intp_f - e_intp_i)) * (
            x_intp - x_intp[0]
        )

        signal.data[x, y, e_intp_i : e_intp_f + 1] = I_intp


def kill_channels_from_mask(mask, signal):
    """

    Parameters
    ----------
    mask :

    signal :


    Returns
    -------

    """
    coords = np.transpose(mask.nonzero())
    coords = list([list(i) for i in coords])
    coords_set = set(tuple(c) for c in coords)
    coords2 = []
    coords2_set = set(coords2)
    print("Calulating spikes ranges...")
    for c in tqdm(coords):
        x, y, e = c

        if ((x, y, e + 1) in coords_set) and ((x, y, e - 1) in coords_set):
            pass
        elif (x, y, e + 1) in coords_set:
            ei = e
            ef = e
            while (x, y, ef + 1) in coords_set:
                ef += 1
            if (x, y, (ei, ef)) in coords2_set:
                pass
            else:
                coords2_set.add((x, y, (ei, ef)))

        elif (x, y, e - 1) in coords_set:
            ei = e
            ef = e
            while (x, y, ei - 1) in coords_set:
                ei -= 1
            if (x, y, (ei, ef)) in coords2_set:
                pass
            else:
                coords2_set.add((x, y, (ei, ef)))
        else:
            coords2.append((x, y, (e, e)))

    print("Removing spikes...")
    for c2 in tqdm(list(coords2_set)):
        # print(c2)
        kill_channel_range(signal, c2)


def expand_mask(mask):
    """

    Parameters
    ----------
    mask :


    Returns
    -------

    """
    x, y, e = mask.shape
    mask1 = np.zeros((x, y, e + 1))
    mask1[:, :, :-1] += mask
    mask1[:, :, 1:] += mask
    return mask1 > 0


def load_results(folder, target_file, print_name=False, processing=None):
    """
    Loads all the files named target_file in folder and corresponding subfolders.
    Parameters
    ----------
    folder : str or path

    target_file : str

    print_name : bool
             (Default value = False)
    processing : function
            processing(value) is applied to all the loaded files before returning them.
            (Useful if some minor processing is needed to the output of load(target_file).
            E.g. processing = lamda x: x[-1] selects the core-loss spectrum image of dual eels "STEM SI.dm4" file)
             (Default value = None)

    Returns
    -------
    dict
            {file_path:load(file)}

    """
    "Assumes structure  /folder/tag1/tag2/.../tagn/n/targe_file"
    results = {}
    extension = target_file.split(".")[-1]

    if extension in ["hspy", "dm4", "dm3"]:
        load = hs.load

    elif extension == "pkl":
        load = pkl_load
    elif extension == "npy":
        load = np.load

    else:
        print("extension not understood")
        return

    for root, dirs, files in os.walk(folder):
        if target_file in files:
            tags = root.replace(folder, "").split(os.path.sep)[1:]

            d = results
            for t in tags:
                if t in d.keys():
                    d = d[t]
                else:
                    if t == tags[-1]:
                        d[t] = []
                        d = d[t]
                    else:
                        d[t] = {}
                        d = d[t]

                if not isinstance(d, dict):
                    if print_name:
                        print(os.path.join(root, target_file))
                    if processing is not None:
                        d.append(processing(load(os.path.join(root, target_file))))
                    else:
                        d.append(load(os.path.join(root, target_file)))
    return results


def _has_negative_energy(signal):
    """True when the signal's last axis contains negative energies.

    The low-loss window contains the zero-loss peak region, so its energy
    axis extends below 0 eV; core-loss axes are typically all-positive.

    This took inspiration from the old load function.
    """
    try:
        axis = signal.axes_manager[-1].axis
    except AttributeError:
        return False
    return bool(np.any(axis < 0))


def split_loaded(loaded):
    """
    Extract the (low-loss, core-loss) pair from a loaded spectrum image.

    ``loaded`` is what :func:`hyperspy.api.load` returns for a spectrum
    image file: a single ``Signal1D`` (e.g. a ``.dm4`` saved by
    DigitalMicrograph), a flat list of signals, or the nested list
    written by the EML acquisition software (one list of per-object
    signals per group, whose last two entries are the low-loss and the
    core-loss images).

    The last two signals are taken as (low-loss, core-loss). When their
    energy axes disambiguate them (the low-loss axis extends below 0 eV),
    the pair is swapped accordingly, so files written in the opposite
    order are also handled.

    Parameters
    ----------
    loaded : Signal1D or list
            Loaded spectrum-image object(s).

    Returns
    -------
    (low_loss, core_loss)
            ``low_loss`` is None when the data has no low-loss reference
            (a single-spectrum-image file).

    """
    if isinstance(loaded, (list, tuple)):
        if len(loaded) == 0:
            raise ValueError("Cannot split an empty signal list")
        first = loaded[0]
        if isinstance(first, (list, tuple)):
            # EML dump: list of per-object lists; use the first group,
            # whose last two signals are (low-loss, core-loss).
            signals = first
        else:
            # Flat list of signals: EML files store (..., low, core) last.
            signals = loaded
        if len(signals) == 0:
            raise ValueError("Cannot split an empty signal list")
        if len(signals) == 1:
            return None, signals[0]
        low_loss, core_loss = signals[-2], signals[-1]
        if _has_negative_energy(core_loss) and not _has_negative_energy(
            low_loss
        ):
            low_loss, core_loss = core_loss, low_loss
        return low_loss, core_loss
    return None, loaded


@dataclass
class LoadedSignal:
    """
    Spectrum image extracted from already-loaded hyperspy signals.

    Attributes
    ----------
    core_loss : Signal1D
            Core-loss image as extracted from the loaded data (not
            cropped).
    low_loss : Signal1D or None
            Low-loss image, when available.
    processed : Signal1D
            Signal to use for the analysis: the core-loss image after
            cropping, ZLP alignment and despiking when preprocessing was
            requested, otherwise ``core_loss`` itself.
    processing : EML_Processing or None
            Object that performed the preprocessing (None when
            preprocessing was disabled).

    """

    core_loss: object
    low_loss: object = None
    processed: object = None
    processing: object = None


def load_signal(loaded, low_loss=None, *, preprocess=False, despike="default",
                long_despike=10, crop=2):
    """
    Load a spectrum image from already-loaded hyperspy signal(s).

    Unlike :func:`load_results`, no folder layout or target file name is
    required: pass the object returned by :func:`hyperspy.api.load` (or
    a path it can load). This is the recommended entry point when the
    spectrum image is obtained in memory, e.g. a ``.dm4`` saved by
    DigitalMicrograph and read with hyperspy, or data transferred by
    another program. By default the data is returned exactly as loaded
    (``preprocess=False``). With ``preprocess=True`` a single-spectrum-
    image file has no low-loss reference: ZLP alignment is then skipped
    (a warning is emitted) and only the cropping/despiking steps are
    applied.

    Parameters
    ----------
    loaded : Signal1D, list or str
            Loaded signal(s), or a path passed to
            :func:`hyperspy.api.load`. Lists follow the layout described
            in :func:`split_loaded`.
    low_loss : Signal1D, optional
            Explicit low-loss image; overrides the one found in
            ``loaded``.
    preprocess : bool
            Crop ``crop`` channels at each end, ZLP-align when a
            low-loss image is available, and despike.
    despike : {"default", None}
            Despiking algorithm. "default" runs the EML despiking
            algorithm; ``None`` keeps the cropped/aligned data untouched
            (e.g. to apply a custom filter afterwards).
    long_despike : int
            Number of EML despiking iterations.
    crop : int
            Channels removed at each end of the energy axis before ZLP
            alignment (0 disables the crop).

    Returns
    -------
    LoadedSignal
            See :class:`LoadedSignal`.

    """
    if isinstance(loaded, (str, os.PathLike)):
        loaded = hs.load(loaded)
    if crop < 0:
        raise ValueError("crop must be >= 0")

    auto_low_loss, core_loss = split_loaded(loaded)
    if low_loss is None:
        low_loss = auto_low_loss

    if not preprocess:
        return LoadedSignal(
            core_loss=core_loss, low_loss=low_loss, processed=core_loss
        )

    cropped = core_loss.isig[crop:-crop] if crop else core_loss
    processing = EML_Processing(cropped, low_loss)
    if low_loss is not None:
        processing.zlp_align()
    else:
        warnings.warn(
            "No low-loss signal available - skipping ZLP alignment."
        )

    if despike == "default":
        processing.long_despike = int(long_despike)
        processing.despike(processing.core_loss)
        processed = processing.core_loss_despiked
    elif despike is None:
        processed = processing.core_loss
    else:
        raise ValueError(
            f"Unknown despike method: {despike!r}; expected 'default' or None"
        )

    return LoadedSignal(
        core_loss=core_loss,
        low_loss=low_loss,
        processed=processed,
        processing=processing,
    )


def pkl_load(file):
    """

    Parameters
    ----------
    file :


    Returns
    -------

    """
    with open(file, "rb") as f:
        a = pkl.load(f)
    return a


def plot_results(results, **kwargs):
    """
    Obsolete
    Parameters
    ----------
    results :

    **kwargs :


    Returns
    -------

    """
    "results is a dictionary with as many parameters as wanted i.e. results[material][beamcurrent][date]=[list of results]"
    flat = unravel(results)

    panels = len(flat.keys())

    r = int(np.sqrt(panels))
    c = int(np.sqrt(panels))

    while r * c != panels:
        r = max(1, r - 1)
        c = panels // r

    plt.clf()
    ii = 0
    for k, l in flat.items():
        ii += 1
        ax = plt.subplot(r, c, ii)
        ax.set_title(k)
        for iii, s in enumerate(l):
            x = s.axes_manager[-1].axis
            y = norm(s.data)
            plt.plot(x, y + iii * 0.5, **kwargs)


def unravel(d, tag=""):
    """

    Parameters
    ----------
    d :

    tag :
             (Default value = "")

    Returns
    -------

    """

    out = {}
    for k, i in d.items():
        tag2 = tag + " " + k

        if isinstance(i, dict):
            out.update(unravel(i, tag2))

        else:
            out[tag2] = i

    return out


import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================================
# Gradient Loss
# ==========================================================

class gradientLoss(nn.Module):

    def __init__(self, penalty='l1'):
        super(gradientLoss, self).__init__()

        self.penalty = penalty

    def forward(self, input):

        # Differences along depth, height and width
        dD = torch.abs(
            input[:, :, 1:, :, :] -
            input[:, :, :-1, :, :]
        )

        dH = torch.abs(
            input[:, :, :, 1:, :] -
            input[:, :, :, :-1, :]
        )

        dW = torch.abs(
            input[:, :, :, :, 1:] -
            input[:, :, :, :, :-1]
        )

        # L2 penalty
        if self.penalty == "l2":

            dD = dD * dD
            dH = dH * dH
            dW = dW * dW

        # Average gradient loss
        loss = (
            torch.mean(dD) +
            torch.mean(dH) +
            torch.mean(dW)
        ) / 3.0

        return loss


# ==========================================================
# 3D Cross-Correlation Loss
# ==========================================================

class crossCorrelation3D(nn.Module):

    def __init__(
        self,
        in_ch,
        kernel=(9, 9, 9),
        voxel_weights=None
    ):

        super(crossCorrelation3D, self).__init__()

        self.in_ch = in_ch
        self.kernel = kernel
        self.voxel_weight = voxel_weights

        # Create the correlation filter.
        # register_buffer makes it a non-trainable tensor
        # that follows the module when moved between devices.

        filt = torch.ones(
            [
                1,
                in_ch,
                self.kernel[0],
                self.kernel[1],
                self.kernel[2]
            ]
        )

        self.register_buffer("filt", filt)

    def forward(self, input, target):

        # Validate input dimensions
        if input.ndim != 5 or target.ndim != 5:
            raise ValueError(
                "Expected 5D tensors with shape [B, C, D, H, W]."
            )

        if input.shape != target.shape:
            raise ValueError(
                f"Input and target shapes must match. "
                f"Got {input.shape} and {target.shape}."
            )

        if input.shape[1] != self.in_ch:
            raise ValueError(
                f"Expected {self.in_ch} channels, "
                f"but received {input.shape[1]}."
            )

        # Ensure filter matches input device and dtype
        filt = self.filt.to(
            device=input.device,
            dtype=input.dtype
        )

        # Squared inputs and cross product
        II = input * input
        TT = target * target
        IT = input * target

        # Padding
        pad = (
            int((self.kernel[0] - 1) / 2),
            int((self.kernel[1] - 1) / 2),
            int((self.kernel[2] - 1) / 2)
        )

        # Local summations using 3D convolution
        T_sum = F.conv3d(
            target, filt, stride=1, padding=pad
        )

        I_sum = F.conv3d(
            input, filt, stride=1, padding=pad
        )

        TT_sum = F.conv3d(
            TT, filt, stride=1, padding=pad
        )

        II_sum = F.conv3d(
            II, filt, stride=1, padding=pad
        )

        IT_sum = F.conv3d(
            IT, filt, stride=1, padding=pad
        )

        # Number of voxels in the local kernel
        kernelSize = (
            self.kernel[0] *
            self.kernel[1] *
            self.kernel[2]
        )

        # Local means
        Ihat = I_sum / kernelSize
        That = T_sum / kernelSize

        # Local cross-correlation calculation
        cross = (
            IT_sum
            - Ihat * T_sum
            - That * I_sum
            + That * Ihat * kernelSize
        )

        # Local variances
        T_var = (
            TT_sum
            - 2 * That * T_sum
            + That * That * kernelSize
        )

        I_var = (
            II_sum
            - 2 * Ihat * I_sum
            + Ihat * Ihat * kernelSize
        )

        # Cross-correlation
        cc = (
            cross * cross /
            (T_var * I_var + 1e-5)
        )

        # Negative correlation is minimized during training
        loss = -1.0 * torch.mean(cc)

        return loss
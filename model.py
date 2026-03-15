from monai.networks.nets import DiffusionModelUNet


def diffusion_model():

    model = DiffusionModelUNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=1,
        num_res_blocks=2,
        channels=(32, 64, 128, 256),
        attention_levels=(False, False, True, True),
        num_head_channels=32
    )

    return model
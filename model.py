import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):


    def __init__(self, in_ch, out_ch, dropout=0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class AttentionGate(nn.Module):


    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, 1, bias=False),
            nn.GroupNorm(8, F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, 1, bias=False),
            nn.GroupNorm(8, F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def forward(self, g, x):
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=True)
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        alpha = self.psi(F.relu(g1 + x1, inplace=True))
        return x * alpha


class T2Enhance(nn.Module):


    def __init__(self, embed_dim=32):
        super().__init__()
        self.t2_conv = nn.Sequential(
            nn.Conv2d(1, embed_dim, 1, bias=False),
            nn.GroupNorm(8, embed_dim),
            nn.ReLU(inplace=True),
        )
        self.c0_conv = nn.Conv2d(1, embed_dim, 1, bias=False)
        self.lge_conv = nn.Conv2d(1, embed_dim, 1, bias=False)
        self.fusion = nn.Conv2d(embed_dim * 3, 3, 1, bias=False)

    def forward(self, x):

        c0 = x[:, 0:1]
        lge = x[:, 1:2]
        t2 = x[:, 2:3]
        extra = x[:, 3:]

        c0_e = self.c0_conv(c0)
        lge_e = self.lge_conv(lge)
        t2_e = self.t2_conv(t2)

        fused = self.fusion(torch.cat([c0_e, lge_e, t2_e], dim=1))
        enhanced_3ch = fused + x[:, :3]

        if extra.shape[1] > 0:
            return torch.cat([enhanced_3ch, extra], dim=1)
        return enhanced_3ch


class SimpleUNet(nn.Module):


    def __init__(self, in_channels=3, num_classes=3, base_channels=64,
                 depth=3, dropout=0.1, use_t2_enhance=True):
        super().__init__()
        self.depth = depth
        self.use_t2_enhance = use_t2_enhance

        if use_t2_enhance:
            self.t2_enhance = T2Enhance(embed_dim=32)


        self.enc_blocks = nn.ModuleList()
        self.pools = nn.ModuleList()
        ch_in = in_channels
        ch_out = base_channels

        for i in range(depth):
            self.enc_blocks.append(DoubleConv(ch_in, ch_out, dropout))
            if i < depth - 1:
                self.pools.append(nn.MaxPool2d(2))
            ch_in = ch_out
            ch_out *= 2


        self.bottleneck = DoubleConv(ch_in, ch_out // 2, dropout)


        self.up_convs = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        self.att_gates = nn.ModuleList()
        ch_dec = ch_out // 2

        for i in range(depth - 1):
            skip_ch = base_channels * (2 ** (depth - 2 - i))
            F_int = min(skip_ch // 2, 64)
            self.att_gates.append(AttentionGate(ch_dec // 2, skip_ch, F_int))
            self.up_convs.append(
                nn.ConvTranspose2d(ch_dec, ch_dec // 2, kernel_size=2, stride=2))
            self.dec_blocks.append(
                DoubleConv(ch_dec // 2 + skip_ch, ch_dec // 2, dropout))
            ch_dec //= 2


        aux_specs = []
        if depth >= 3:
            aux_specs.append((depth - 3, base_channels * 2, 2))
        if depth >= 4:
            aux_specs.insert(0, (depth - 4, base_channels * 4, 4))
        self.aux_specs = aux_specs
        self.aux_heads = nn.ModuleList([
            nn.Conv2d(ch, num_classes, 1) for _, ch, _ in aux_specs
        ])


        self.final_conv = nn.Conv2d(ch_dec, num_classes, kernel_size=1)

    def forward(self, x):
        if self.use_t2_enhance:
            x = self.t2_enhance(x)


        skips = []
        for i, enc in enumerate(self.enc_blocks):
            x = enc(x)
            skips.append(x)
            if i < len(self.pools):
                x = self.pools[i](x)


        x = self.bottleneck(x)


        aux_outputs = []
        aux_idx = 0

        for i, (up, att, dec) in enumerate(zip(self.up_convs, self.att_gates, self.dec_blocks)):
            x = up(x)
            skip = skips[self.depth - 2 - i]
            gated_skip = att(x, skip)
            if x.shape[2:] != gated_skip.shape[2:]:
                x = F.interpolate(x, size=gated_skip.shape[2:], mode='bilinear',
                                  align_corners=True)
            x = torch.cat([x, gated_skip], dim=1)
            x = dec(x)

            if aux_idx < len(self.aux_specs) and self.aux_specs[aux_idx][0] == i:
                _, _, scale = self.aux_specs[aux_idx]
                aux_out = self.aux_heads[aux_idx](x)
                aux_out = F.interpolate(aux_out, scale_factor=scale, mode='bilinear',
                                        align_corners=True)
                aux_outputs.append(aux_out)
                aux_idx += 1

        main_out = self.final_conv(x)
        return main_out, aux_outputs


if __name__ == "__main__":
    from config import cfg

    s1 = SimpleUNet(3, cfg.stage1_num_classes, cfg.base_channels,
                    cfg.encoder_depth, cfg.dropout, cfg.use_t2_enhance)
    x1 = torch.randn(2, 3, 256, 256)
    m1, a1 = s1(x1)
    print(f"Stage1: {x1.shape} -> {m1.shape}, {len(a1)} aux, "
          f"{sum(p.numel() for p in s1.parameters())/1e6:.2f}M")

    s2 = SimpleUNet(cfg.stage2_in_channels, cfg.stage2_num_classes, cfg.base_channels,
                    cfg.encoder_depth, cfg.dropout, cfg.use_t2_enhance)
    x2 = torch.randn(2, 4, 256, 256)
    m2, a2 = s2(x2)
    print(f"Stage2: {x2.shape} -> {m2.shape}, {len(a2)} aux, "
          f"{sum(p.numel() for p in s2.parameters())/1e6:.2f}M")

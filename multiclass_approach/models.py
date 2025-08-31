import torch
import torch.nn as nn


class Conv2dWithConstraint(nn.Conv2d):
    def __init__(self, *args, max_norm: int = 1, **kwargs):
        self.max_norm = max_norm
        super(Conv2dWithConstraint, self).__init__(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super(Conv2dWithConstraint, self).forward(x)


class EEGNet(nn.Module):
    def __init__(self,
                 chunk_size: int = 151,
                 num_electrodes: int = 60,
                 F1: int = 4, ## orig 8
                 F2: int = 8, ## orig 16
                 D: int = 2,
                 num_classes: int = 2,
                 kernel_1: int = 64,
                 kernel_2: int = 16,
                 dropout: float = 0.25):
        super(EEGNet, self).__init__()
        self.F1 = F1
        self.F2 = F2
        self.D = D
        self.chunk_size = chunk_size
        self.num_classes = num_classes
        self.num_electrodes = num_electrodes
        self.kernel_1 = kernel_1
        self.kernel_2 = kernel_2
        self.dropout = dropout

        self.block1 = nn.Sequential(
            nn.Conv2d(1, self.F1, (1, self.kernel_1), stride=1, padding=(0, self.kernel_1 // 2), bias=False),
            nn.BatchNorm2d(self.F1, momentum=0.01, affine=True, eps=1e-3),
            Conv2dWithConstraint(self.F1,
                                 self.F1 * self.D, (self.num_electrodes, 1),
                                 max_norm=1,
                                 stride=1,
                                 padding=(0, 0),
                                 groups=self.F1,
                                 bias=False), nn.BatchNorm2d(self.F1 * self.D, momentum=0.01, affine=True, eps=1e-3),
            nn.ELU(), nn.AvgPool2d((1, 4), stride=4), nn.Dropout(p=dropout))

        self.block2 = nn.Sequential(
            nn.Conv2d(self.F1 * self.D,
                      self.F1 * self.D, (1, self.kernel_2),
                      stride=1,
                      padding=(0, self.kernel_2 // 2),
                      bias=False,
                      groups=self.F1 * self.D),
            nn.Conv2d(self.F1 * self.D, self.F2, 1, padding=(0, 0), groups=1, bias=False, stride=1),
            nn.BatchNorm2d(self.F2, momentum=0.01, affine=True, eps=1e-3), nn.ELU(), nn.AvgPool2d((1, 8), stride=8),
            nn.Dropout(p=dropout))

        self.lin = nn.Linear(self.feature_dim(), num_classes, bias=False)

    def feature_dim(self):
        with torch.no_grad():
            mock_eeg = torch.zeros(1, 1, self.num_electrodes, self.chunk_size)

            mock_eeg = self.block1(mock_eeg)
            mock_eeg = self.block2(mock_eeg)

        return self.F2 * mock_eeg.shape[3]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r'''
        Args:
            x (torch.Tensor): EEG signal representation, the ideal input shape is :obj:`[n, 60, 151]`. Here, :obj:`n` corresponds to the batch size, :obj:`60` corresponds to :obj:`num_electrodes`, and :obj:`151` corresponds to :obj:`chunk_size`.

        Returns:
            torch.Tensor[number of sample, number of classes]: the predicted probability that the samples belong to the classes.
        '''
        x = self.block1(x)
        x = self.block2(x)
        x = x.flatten(start_dim=1)
        #x = self.lin(x)

        return x



class EEGNetLSTM(nn.Module):
    def __init__(self, eegnet_params, lstm_hidden_dim, num_layers, num_classes=4):
        super(EEGNetLSTM, self).__init__()
        self.eegnet = EEGNet(**eegnet_params)
        self.eeg_feature_dim = self.eegnet.feature_dim()
        self.lstm = nn.LSTM(input_size=self.eeg_feature_dim, hidden_size=lstm_hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(lstm_hidden_dim, num_classes)

    def forward(self, x):
        batch_size, num_seqs, channels, time_steps = x.shape
        # Redimensionar x para dividirlo en num_sequences
        x = x.view(batch_size * num_seqs, channels, time_steps)
        # (batch_size * num_sequences, 1, channels, sequence_length)
        x = x.unsqueeze(1)
        # (batch_size * num_sequences, eegnet_output_dim)
        eegnet_features = self.eegnet(x)  # (batch_size * sequence_size, eegnet_output_dim)
        # (batch_size, num_sequences, eegnet_output_dim)
        eegnet_features = eegnet_features.view(batch_size, num_seqs, -1)
        lstm_output, _ = self.lstm(eegnet_features)
        final_output = lstm_output[:, -1, :]
        return self.fc(final_output)#.view(-1)


class AR_EEGNet_Model(nn.Module):
    def __init__(self, eegnet_params, lstm_hidden_dim, lstm_num_layers, num_classes):
        super().__init__()
        self.encoder = EEGNet(**eegnet_params)
        self.encoder_out_dim = self.encoder.feature_dim()
        # num_lags se inicializa a None y se define al primer forward
        self.num_lags = None
        # Estos parámetros se inicializan cuando conocemos num_lags
        self.C = None
        self.H = nn.Linear(self.encoder_out_dim, num_classes, bias=False)
        self.noise_cholesky = nn.Parameter(torch.eye(self.encoder_out_dim) * 0.1)

    def _init_AR_params(self, num_lags, device):
        # Inicializa coeficientes C con el número correcto de retardos
        self.C = nn.Parameter(torch.randn(num_lags, self.encoder_out_dim, self.encoder_out_dim).to(device) * 0.01)
        self.num_lags = num_lags

    def forward(self, past_inputs):
        """
        past_inputs: (batch, seq, channels, time)
        seq = num_lags + 1
        """
        B, S, C, T = past_inputs.shape

        if self.num_lags is None:
            self._init_AR_params(S - 1, past_inputs.device)
        else:
            assert S == self.num_lags + 1, \
                f"Se esperaba una secuencia con {self.num_lags + 1} pasos, pero tiene {S}"

        # embeddings por ventana
        Z = []
        for i in range(S):
            z_i = self.encoder(past_inputs[:, i, :, :].unsqueeze(1))  # (B, encoder_out_dim)
            Z.append(z_i)
        Z = torch.stack(Z, dim=1)  # (B, seq, encoder_out_dim)

        # suma autorregresiva
        Z_t = torch.zeros(B, Z.size(2), device=past_inputs.device)
        for i in range(self.num_lags):
            Z_t += Z[:, i, :] @ self.C[i]

        # ruido gaussiano
        L = torch.tril(self.noise_cholesky)
        eps = torch.randn_like(Z_t) @ L.T
        Z_t_noisy = Z_t + eps

        return self.H(Z_t_noisy)





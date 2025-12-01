#!/usr/bin/env python3
"""
Run Part 2 (sequence modeling) examples headlessly and save visualizations.

This script imports the provided RNN/LSTM/GRU example modules, runs their
generation logic programmatically, captures the hidden-state activations over
time, and saves heatmap PNG files and prints the generated text.

Usage: python3 run_part2.py
"""
import importlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

MODULES = [
    'RNN_hello_world',
    'RNN_nn_hello_world',
    'LSTM',
    'GRU'
]

def run_module(name, start_char='h', length=20, out_prefix=None):
    mod = importlib.import_module(name)
    print(f"--- Running {name} ---")

    # Determine helpers in module
    one_hot = getattr(mod, 'one_hot')
    char_to_ix = getattr(mod, 'char_to_ix')
    ix_to_char = getattr(mod, 'ix_to_char')
    model = getattr(mod, 'model')

    # Some modules expose init_hidden as a function or as model method
    init_hidden = getattr(mod, 'init_hidden', None)
    if init_hidden is None and hasattr(model, 'init_hidden'):
        init_hidden = model.init_hidden

    # Build input tensor
    input_tensor = one_hot(char_to_ix[start_char], len(char_to_ix)).unsqueeze(0)

    # Prepare hidden
    hidden = init_hidden()

    generated = start_char
    hidden_states = []

    model.eval()
    with np.errstate(all='ignore'):
        for _ in range(length):
            # Forward one step. Many modules expect (input, hidden) and return (out, hidden)
            out_hidden = model(input_tensor, hidden)
            # out_hidden could be tuple (out, hidden) or (out, (h,c))
            if isinstance(out_hidden, tuple) and len(out_hidden) >= 2:
                output = out_hidden[0]
                hidden = out_hidden[1]
            else:
                # fallback
                output = out_hidden

            # extract a numeric hidden state vector for plotting
            h_state = None
            # Cases: hidden is tensor, tuple (h,c), or list
            if hasattr(hidden, 'detach'):
                try:
                    h_state = hidden.squeeze(0).squeeze(0).detach().numpy()
                except Exception:
                    try:
                        h_state = hidden.detach().numpy().ravel()
                    except Exception:
                        h_state = None
            elif isinstance(hidden, tuple) or isinstance(hidden, list):
                # LSTM: hidden is (h, c)
                hh = hidden[0]
                try:
                    h_state = hh.squeeze(0).squeeze(0).detach().numpy()
                except Exception:
                    try:
                        h_state = np.array(hh).ravel()
                    except Exception:
                        h_state = None

            if h_state is None:
                # fallback to zeros
                h_state = np.zeros(16)

            hidden_states.append(h_state)

            # pick predicted char from output tensor
            try:
                # output shape cases: (1,1,vocab) or similar
                idx = None
                if hasattr(output, 'argmax'):
                    # many outputs are torch tensors
                    try:
                        idx = int(output[0, 0].argmax().item())
                    except Exception:
                        # try different indexing
                        idx = int(output.argmax().item())
                else:
                    # numpy
                    idx = int(np.argmax(output))
                char = ix_to_char[idx]
            except Exception:
                # fallback: reuse start_char
                char = start_char

            generated += char
            input_tensor = one_hot(char_to_ix[char], len(char_to_ix)).unsqueeze(0)

    print("Generated text:", generated)

    # Save heatmap
    hs = np.array(hidden_states).T
    plt.figure(figsize=(10, 4))
    plt.imshow(hs, aspect='auto', cmap='viridis')
    plt.colorbar(label='Activation')
    plt.xlabel('Time Step')
    plt.ylabel('Hidden Unit')
    plt.title(f'{name} Hidden State Activations')
    if out_prefix is None:
        out_prefix = name
    out_path = f"{out_prefix}_hidden_states.png"
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved heatmap to {out_path}\n")


if __name__ == '__main__':
    for m in MODULES:
        try:
            run_module(m, start_char='h', length=20)
        except Exception as e:
            print(f"Error while running {m}: {e}\n")

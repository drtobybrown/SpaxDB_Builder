# Stub for analysis - formatter only used in commented-out plotting
class formatter:
    @staticmethod
    def figure(wide=False, aspect_ratio=1):
        import matplotlib.pyplot as plt
        return plt.figure(figsize=(6, 6))

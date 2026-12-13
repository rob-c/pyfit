// The numbers of TMath::Vavilov and VavilovI over every region the CERNLIB fits divide kappa into.
void vavilov() {
   for (double kappa : {0.01, 0.015, 0.02, 0.035, 0.05, 0.08, 0.099, 0.12, 0.15, 0.19, 0.22, 0.25, 0.28,
                        0.29, 0.3, 0.5, 1., 2.5, 6., 10., 12.})
      for (double beta2 : {0., 0.04, 0.3, 0.7, 1.})
         for (double x : {-5., -3.03, -2.6, -1.3, -0.2, 0.6, 2.4, 7.5, 19., 40.})
            printf("%g %g %g %.17g %.17g\n", kappa, beta2, x, TMath::Vavilov(x, kappa, beta2),
                   TMath::VavilovI(x, kappa, beta2));
}

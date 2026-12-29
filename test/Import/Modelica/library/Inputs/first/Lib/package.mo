package Lib
    package Constants
        final constant Real pi = 2 * Lib.Functions.asin(1);
        final constant Real invalid = missingFunction(1);
    end Constants;

    // This package contains errors that must not be reported, unless needed.
    package Functions
        function asin
            input Real u;
            output Real y;
            external "builtin" y = asin(u);
        end asin;

        function invalid
            input Real u;
            output Real y;
        algorithm
            y := missingFunction(u);
        end invalid;
    end Functions;

    annotation(version = "1.0.0");
end Lib;

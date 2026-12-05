#pragma once

namespace qk::fx_forward {

struct ForwardInputs {
    double spot{0.0};
    double domestic_rate{0.0};
    double foreign_rate{0.0};
    double time_to_maturity{0.0};
};

double forward_rate(const ForwardInputs& inputs);

double long_forward_present_value(const ForwardInputs& inputs, double contracted_rate, double foreign_notional);

}
